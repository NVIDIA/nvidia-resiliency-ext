#include "svcref.h"
#include "config.h"
#include "logging.h"
#include "net_utils.h"
#include "server.h"
#include "service_client.h"

#include <algorithm>
#include <boost/asio/error.hpp>
#include <boost/asio/io_context.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <boost/asio/read_until.hpp>
#include <boost/beast/core/flat_buffer.hpp>
#include <boost/beast/core/tcp_stream.hpp>
#include <boost/beast/http.hpp>
#include <boost/dll/runtime_symbol_info.hpp>
#include <boost/process.hpp>
#include <boost/process/execute.hpp>
#include <boost/process/v2/ext/exe.hpp>
#include <boost/process/v2/pid.hpp>
#include <boost/system/error_code.hpp>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <atomic>
#include <charconv>
#include <chrono>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace std::chrono_literals;
namespace http = boost::beast::http;

static constexpr auto ProbeTimeout   = 2s;
static constexpr auto ReleaseTimeout = 1s;
static constexpr auto RetryInterval  = 200ms;

static std::string LocalAddress(uint16_t serverIndex)
{ return fmt::format("localhost:{}", static_cast<uint16_t>(checkpoint::ipc::Message::Port + serverIndex)); }

// A peer that cannot be reached in time reads as an unknown status.
static auto
MsgPeer(std::string_view const& address, std::string_view const& target, std::string_view const& peer, std::chrono::nanoseconds timeout)
{
    struct Response
    {
        http::status status{};
        std::string  body;
    };
    boost::asio::io_context ioc;
    auto [endpoint, results] = ResolveEndpoint(ioc, address);
    boost::beast::tcp_stream         stream(ioc);
    http::request<http::string_body> request{http::verb::post, target, HttpVersion11};
    request.set(http::field::host, fmt::format("{}:{}", endpoint.host(), endpoint.port()));
    if (!peer.empty()) { request.set(SvcRef::PeerHeader, peer); }
    request.prepare_payload();
    boost::beast::flat_buffer         buffer;
    http::response<http::string_body> response;
    boost::system::error_code         ec = boost::asio::error::timed_out;
    stream.expires_after(timeout);
    stream.async_connect(results, [&](boost::system::error_code connectError, auto const& /* connected */) {
        if (connectError)
        {
            ec = connectError;
            return;
        }
        http::async_write(stream, request, [&](boost::system::error_code writeError, size_t /* written */) {
            if (writeError)
            {
                ec = writeError;
                return;
            }
            http::async_read(stream, buffer, response, [&](boost::system::error_code readError, size_t /* read */) { ec = readError; });
        });
    });
    ioc.run();
    boost::system::error_code ignored;
    ignored = stream.socket().shutdown(boost::asio::ip::tcp::socket::shutdown_both, ignored);
    if (ec) { return Response{.status = http::status::unknown, .body = {}}; }
    return Response{.status = response.result(), .body = std::move(response.body())};
}

// Tokens start at one, so zero means the text is not a token.
static uint64_t ParseToken(std::string_view text)
{
    uint64_t   token  = 0;
    auto const parsed = std::from_chars(text.data(), text.data() + text.size(), token);
    return parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() ? token : 0;
}

static bool ProcessAlive(uint64_t pid)
{
    if (pid == 0) { return false; }
    boost::system::error_code error;
    static_cast<void>(boost::process::v2::ext::exe(static_cast<boost::process::v2::pid_type>(pid), error));
    // Only a definite lookup failure counts as exited; a zombie has no executable and reads as exited.
    return !(error == boost::system::errc::no_such_file_or_directory || error == boost::system::errc::no_such_process
             || error == boost::system::errc::invalid_argument);
}

static void SvcPing(uint16_t index)
{
    SUPPRESS_WARNINGS_START
    SUPPRESS_CLANG_WARNING("-Wexit-time-destructors")
    static std::mutex PingMutex;
    SUPPRESS_WARNINGS_END

    std::scoped_lock lock(PingMutex);
    auto             selfLoc   = boost::dll::this_line_location();
    auto             svcExeLoc = selfLoc.parent_path() / "checkpoint_server";
    if (TryConnectToCheckpointService(LocalSvrPeer, index)) { return; }
    if (checkpoint::config::GetConfigValue<checkpoint::config::SvcDisableAutoLaunch>())
    {
        throw std::runtime_error("Externally managed checkpoint service is unavailable");
    }
    if (!checkpoint::config::GetConfigValue<checkpoint::config::ServerDisableInproc>())
    {
        EnsureInprocServer(index);
        return;
    }

    auto const deadline = std::chrono::steady_clock::now() + ServerWaitTimeout;
    while (true)
    {
        std::string                line;
        boost::asio::io_context    ctx;
        boost::asio::readable_pipe output(ctx);
        boost::system::error_code  ec;
        auto proc = boost::process::default_process_launcher()(ctx,
                                                               ec,
                                                               svcExeLoc,
                                                               std::vector<std::string>{"--index", std::to_string(index)},
                                                               boost::process::process_stdio{.in = {}, .out = output, .err = stderr});
        if (ec)
        {
            fmt::print(stderr,
                       "[native_ckpt:cli][ERROR] SvcPing from {} cannot launch svcbin={}: {}\n",
                       selfLoc.string(),
                       svcExeLoc.string(),
                       ec.message());
            throw std::runtime_error("Failed to launch the checkpoint service");
        }
        do { boost::asio::read_until(output, boost::asio::dynamic_buffer(line), '\n', ec); } while (ec == boost::asio::error::interrupted);
        proc.detach();
        // A candidate that lost the election to a closing daemon asks to be launched again.
        if (line != "RETRY\n" || std::chrono::steady_clock::now() >= deadline) { break; }
        std::this_thread::sleep_for(RetryInterval);
    }

    // Both the elected daemon and losing candidates write READY only after the
    // elected service answers a ping. The two short attempts inside TryConnect
    // cover a final scheduling edge without a second readiness policy here.
    if (!TryConnectToCheckpointService(LocalSvrPeer, index))
    {
        throw std::runtime_error("Failed to start or connect to checkpoint service");
    }
}

SvcRef::InProc::InProc()
{ Instance_()._inProcCounter++; }

SvcRef::InProc::~InProc()
{
    Instance_()._inProcCounter--;
    Instance_()._changed.notify_all();
}

SvcRef::LocalProcSrv::LocalProcSrv()
{
    Instance_()._localProcCounterSrv++;
    Instance_()._activated = true;
}
SvcRef::LocalProcSrv::~LocalProcSrv()
{ Instance_()._localProcCounterSrv--; }
SvcRef::RemoteProcSrv::RemoteProcSrv()
{
    Instance_()._remoteProcCounterSrv++;
    Instance_()._activated = true;
}
SvcRef::RemoteProcSrv::~RemoteProcSrv()
{ Instance_()._remoteProcCounterSrv--; }

SvcRef::LocalProcCli::LocalProcCli(uint16_t serverIndexIn) : pid(CurrentPid()), serverIndex(serverIndexIn)
{
    if (Instance_()._localProcCounterCli == 0) { SvcPing(serverIndex); }
    auto const deadline = std::chrono::steady_clock::now() + ServerWaitTimeout;
    while (true)
    {
        auto const response = MsgPeer(LocalAddress(serverIndex), fmt::format("/api/acquirelocalref/{}", pid), {}, ProbeTimeout);
        if (response.status == http::status::not_found)
        {
            fmt::print(stderr, "[native_ckpt:cli][WARN] Checkpoint service on port {} does not track service references\n", serverIndex);
            break;
        }
        token = response.status == http::status::ok ? ParseToken(response.body) : 0;
        if (token != 0) { break; }
        if (std::chrono::steady_clock::now() >= deadline)
        {
            throw std::runtime_error(fmt::format("Checkpoint service on port {} took no reference", serverIndex));
        }
        // The service closed after it answered, so a live one is ensured again.
        std::this_thread::sleep_for(RetryInterval);
        SvcPing(serverIndex);
    }
    Instance_()._localProcCounterCli++;
}

SvcRef::LocalProcCli::~LocalProcCli()
{
    Instance_()._localProcCounterCli--;
    MsgPeer(LocalAddress(serverIndex), fmt::format("/api/releaselocalref/{}/{}", pid, token), {}, ReleaseTimeout);
}

SvcRef::RemoteProcCli::RemoteProcCli(std::string remotePeerIn, std::string_view const& self) : remotePeer(std::move(remotePeerIn))
{
    auto const deadline = std::chrono::steady_clock::now() + ServerWaitTimeout;
    while (true)
    {
        auto const response = MsgPeer(remotePeer, "/api/peer/acquireref", self, ProbeTimeout);
        if (response.status == http::status::ok)
        {
            token = ParseToken(response.body);
            break;
        }
        if (std::chrono::steady_clock::now() >= deadline)
        {
            throw std::runtime_error(fmt::format("Coordinator {} did not accept a service reference within {}s",
                                                 remotePeer,
                                                 std::chrono::duration_cast<std::chrono::seconds>(ServerWaitTimeout).count()));
        }
        std::this_thread::sleep_for(RetryInterval);
    }
    Instance_()._remoteProcCounterCli++;
    auto&            service = Instance_();
    std::scoped_lock lock(service._mutex);
    service._remoteProcCli.insert(remotePeer);
}

SvcRef::RemoteProcCli::~RemoteProcCli()
{
    Instance_()._remoteProcCounterCli--;
    MsgPeer(remotePeer, fmt::format("/api/peer/releaseref/{}", token), {}, ReleaseTimeout);
    auto& service = Instance_();
    {
        std::scoped_lock lock(service._mutex);
        service._remoteProcCli.erase(service._remoteProcCli.find(remotePeer));
    }
    service._changed.notify_all();
}

std::shared_ptr<SvcRef::InProc> SvcRef::AcquireInProc_()
{
    std::scoped_lock lock(_mutex);
    return std::make_shared<SvcRef::InProc>();
}

std::shared_ptr<SvcRef::LocalProcCli>
SvcRef::CliAcquireLocalProc_(uint16_t serverIndex)    // NOLINT(readability-convert-member-functions-to-static)
{ return std::make_shared<SvcRef::LocalProcCli>(serverIndex); }

std::shared_ptr<SvcRef::RemoteProcCli>
SvcRef::CliAcquireRemoteProc_(std::string             remotePeer,    // NOLINT(readability-convert-member-functions-to-static)
                              std::string_view const& self)
{ return std::make_shared<SvcRef::RemoteProcCli>(std::move(remotePeer), self); }

uint64_t SvcRef::SvrAcquireLocalProcRef_(uint64_t pid)
{
    uint64_t token = 0;
    {
        std::scoped_lock lock(_mutex);

        auto ref   = std::make_shared<SvcRef::LocalProcSrv>();
        ref->pid   = pid;
        ref->token = token = ++_token;
        _localProcSrv.push_back(std::move(ref));
    }
    INFO("Service reference acquired by pid={}", pid);
    return token;
}

void SvcRef::SvrReleaseLocalProcRef_(uint64_t pid, uint64_t token)
{
    size_t released = 0;
    {
        std::scoped_lock lock(_mutex);
        released = std::erase_if(_localProcSrv, [&](auto const& ref) { return ref->pid == pid && ref->token == token; });
    }
    _changed.notify_all();
    if (released != 0) { INFO("Service reference released by pid={}", pid); }
}

uint64_t SvcRef::SvrAcquireRemoteProcRef_(std::string peer)
{
    uint64_t token = 0;
    {
        std::scoped_lock lock(_mutex);

        auto ref   = std::make_shared<SvcRef::RemoteProcSrv>();
        ref->peer  = peer;
        ref->token = token = ++_token;
        _remoteProcSrv.push_back(std::move(ref));
    }
    INFO("Service reference acquired by peer={}", peer);
    return token;
}

void SvcRef::SvrReleaseRemoteProcRef_(std::string_view const& /* peer */, uint64_t token)
{
    std::shared_ptr<RemoteProcSrv> released;
    {
        std::scoped_lock lock(_mutex);
        auto const       ref = std::ranges::find_if(_remoteProcSrv, [&](auto const& candidate) { return candidate->token == token; });
        if (ref == _remoteProcSrv.end()) { return; }
        released = *ref;
        _remoteProcSrv.erase(ref);
    }
    _changed.notify_all();
    INFO("Service reference released by peer={}", released->peer);
}

void SvcRef::SvrReleaseLocalProcRefs(uint64_t pid)
{
    auto&  self     = Instance_();
    size_t released = 0;
    {
        std::scoped_lock lock(self._mutex);
        released = std::erase_if(self._localProcSrv, [pid](auto const& ref) { return ref->pid == pid; });
    }
    self._changed.notify_all();
    if (released != 0) { INFO("Released {} service reference(s) held by exiting pid={}", released, pid); }
}

uint64_t SvcRef::CurrentPid()
{ return static_cast<uint64_t>(boost::process::v2::current_pid()); }

SvcRef& SvcRef::Instance_()
{
    // Its ok all local servers can share the same svcref. They all spin down together
    static auto* Instance = new SvcRef();    // NOLINT(cppcoreguidelines-owning-memory)
    return *Instance;
}

void SvcRef::WaitUntilIdle_()
{
    // Runs without the lock, since a process lookup or a ping can take seconds.
    auto const referenced = [this] {
        if (_inProcCounter.load() != 0) { return true; }
        std::vector<std::shared_ptr<LocalProcSrv>> processes;
        std::set<std::string>                      peers;
        {
            std::scoped_lock lock(_mutex);
            processes.assign(_localProcSrv.begin(), _localProcSrv.end());
            for (auto const& ref : _remoteProcSrv) { peers.insert(ref->peer); }
            peers.insert(_remoteProcCli.begin(), _remoteProcCli.end());
        }
        for (auto const& process : processes)
        {
            if (ProcessAlive(process->pid)) { return true; }
            size_t reaped = 0;
            {
                std::scoped_lock lock(_mutex);
                reaped = std::erase(_localProcSrv, process);
            }
            if (reaped != 0) { INFO("Service reference of exited pid={} reaped", process->pid); }
        }
        // A peer's reference, or one this process holds on another daemon, counts while that daemon answers.
        return std::ranges::any_of(
            peers, [](auto const& peer) { return MsgPeer(peer, "/api/ping", {}, ProbeTimeout).status == http::status::ok; });
    };
    auto const now = std::chrono::steady_clock::now();
    auto const graceEnd
        = now + std::chrono::seconds{checkpoint::config::GetConfigValue<checkpoint::config::ServerAutoShutdownTimeoutSeconds>()};
    auto const scanInterval
        = std::chrono::seconds{checkpoint::config::GetConfigValue<checkpoint::config::ServerReferenceScanIntervalSeconds>()};
    auto nextCensus = now;
    while (true)
    {
        bool const       live = referenced();
        std::unique_lock lock(_mutex);
        auto const       current   = std::chrono::steady_clock::now();
        bool const       graceOver = _activated || current >= graceEnd;
        if (!live && graceOver)
        {
            INFO("No service reference remains; the checkpoint service is winding down");
            return;
        }
        if (_inProcCounter.load() == 0 && _localProcSrv.empty() && !_remoteProcSrv.empty() && current >= nextCensus)
        {
            std::vector<std::string> peers;
            for (auto const& ref : _remoteProcSrv) { peers.push_back(ref->peer); }
            lock.unlock();
            INFO("Waiting for peer references: {}", fmt::join(peers, ", "));
            lock.lock();
            nextCensus = current + scanInterval;
        }
        auto const wakeAt = graceOver ? current + scanInterval : std::min(current + scanInterval, graceEnd);
        _changed.wait_until(lock, wakeAt);
    }
}
