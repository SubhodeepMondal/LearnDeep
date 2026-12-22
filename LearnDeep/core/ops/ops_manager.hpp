#ifndef _LEARNDEEP_OPS_MANAGER_
#define _LEARNDEEP_OPS_MANAGER_

#include <memory>
#include <mutex>
#include <string>
#include <string_view>

#include <api/ops_api.h>

#include "ops_registry.hpp"

// Registry-backed factory for ops behaviors. Unlike callbacks, ops behaviors
// are owned by the graph/runtime (graph takes them after wiring, eager paths
// release after compute), so the manager does not retain ownership.
class OpsManager {
public:
  static OpsManager &instance();

  bool registerBehavior(std::string_view name,
                        tf::ops::behavior_factory factory);

  // Creates a new ops behavior instance. Caller takes ownership.
  std::unique_ptr<tf::ops::behavior>
  createBehavior(std::string_view name, const tf::ops::config &config = {});

private:
  OpsManager() = default;

  mutable std::mutex mutex_;
  OpsRegistry ops_registry_;
};

#endif // _LEARNDEEP_OPS_MANAGER_
