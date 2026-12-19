#ifndef _LEARNDEEP_OPS_REGISTRY_
#define _LEARNDEEP_OPS_REGISTRY_

// C++ Headers
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

// Library Headers
#include <api/ops_api.h>

// Internal registry behind tf::ops::registerBehavior(). It stores public
// behavior factories only; graph/runtime owns the objects they return.
class OpsRegistry {
public:
  using OpsFactory = tf::ops::behavior_factory;

  bool registerOps(const std::string &ops_type, OpsFactory factory);

  // Returns a copy so the caller can invoke the factory without holding a
  // registry lock. An empty factory means the type is not registered.
  OpsFactory factory(const std::string &ops_type) const;

  bool contains(const std::string &ops_type) const;

private:
  std::unordered_set<std::string> ops_names_;
  std::unordered_map<std::string, OpsFactory> ops_factories_;
};

#endif // _LEARNDEEP_OPS_REGISTRY_