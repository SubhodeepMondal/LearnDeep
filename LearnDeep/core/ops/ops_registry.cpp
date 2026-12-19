#include "ops_registry.hpp"

#include <absl/log/log.h>
#include <utility>

bool OpsRegistry::registerOps(const std::string &ops_type, OpsFactory factory) {
  if (ops_type.empty() || !factory) {
    LOG(ERROR) << "Cannot register an op with an empty name or factory.\n";
    return false;
  }
  if (!ops_names_.insert(ops_type).second) {
    LOG(ERROR) << "Op '" << ops_type << "' is already registered.\n";
    return false;
  }

  ops_factories_.insert_or_assign(ops_type, std::move(factory));
  return true;
}

OpsRegistry::OpsFactory
OpsRegistry::factory(const std::string &ops_type) const {
  auto it = ops_factories_.find(ops_type);
  return it == ops_factories_.end() ? OpsFactory{} : it->second;
}

bool OpsRegistry::contains(const std::string &ops_type) const {
  return ops_factories_.count(ops_type) != 0;
}