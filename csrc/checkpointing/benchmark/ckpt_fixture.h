#pragma once

#include "CommonMacros.h"
#include "byte_storage.h"
#include "state.h"
#include "tensor.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>

using FixtureFunc = void (*)(StateTree& tree, std::filesystem::path const& ckptDir);

inline constexpr uint32_t NumSnapshots = 5;

struct CheckpointTestContext
{
    bool     outofproc{false};
    uint16_t ranksPerNode{4};
    uint64_t memLimit{4ull * 1024 * 1024 * 1024};    // 16GB default limit for testing

    std::unique_ptr<StateTree>                     globalRegistry;
    std::unordered_set<std::unique_ptr<StateTree>> localRegistries;
    std::vector<std::vector<char>>                 blobStorage;

    std::mutex              mutex;
    std::atomic<bool>       stopRequested{false};
    uint32_t                completedRanks{0};
    Rank                    worldSize{0};
    FixtureFunc             fixtureFunc{nullptr};
    std::filesystem::path   ckptDir;
    std::exception_ptr      workerException;    // first exception captured from any worker
    std::condition_variable cv;
};

// Walks the registry once (with placeholder rank/worldSize) to find the maximum
// rank present in any ShardedTensor node, then returns that value + 1 as worldSize.
Rank InferWorldSize(StateTree const& tree);

// Loads a serialized state registry from `path` and stores it in `ctx.globalRegistry`,
// then sets `ctx.worldSize` via InferWorldSize and populates `ctx.localRegistries`.
void LoadStateRegistryFromPath(CheckpointTestContext& ctx, std::filesystem::path const& path);

// Per-rank driver loop. Waits on `ctx.fixtureFunc`; calls it on each iteration; bumps
// `ctx.completedRanks` and notifies once all ranks have finished. Exits when `ctx.stopRequested`.
void RunCheckpointClient(CheckpointTestContext& ctx, StateTree& tree);

// Submits every snapshot without waiting for durability or validating its contents.
void SaveCheckpointOnly(StateTree& tree, std::filesystem::path const& ckptDir);

// Waits for snapshot durability before validating this rank's saved contents.
void SaveCheckpointAndValidate(StateTree& tree, std::filesystem::path const& ckptDir);

// Spins up one driver thread per rank in `ctx.localRegistries`, each running
// RunCheckpointClient. Caller must later call JoinClientThreads.
std::vector<std::thread> StartClientThreads(CheckpointTestContext& ctx);

// Sets stopRequested, notifies all waiters, joins every thread.
void JoinClientThreads(CheckpointTestContext& ctx, std::vector<std::thread>& tasks);

// Synchronously runs `func` on every driver thread: sets ctx.fixtureFunc / ctx.ckptDir,
// notifies, then waits for all ranks to finish.
void RunOnAllRanks(CheckpointTestContext& ctx, FixtureFunc func, std::filesystem::path const& ckptDir);
