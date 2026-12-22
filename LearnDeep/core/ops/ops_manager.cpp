#include "ops_manager.hpp"

#include <absl/log/log.h>

#include <memory>
#include <mutex>
#include <string>
#include <utility>

OpsManager &OpsManager::instance() {
  static OpsManager *ops_manager = new OpsManager;
  return *ops_manager;
}

bool OpsManager::registerBehavior(std::string_view name,
                                  tf::ops::behavior_factory factory) {
  std::lock_guard<std::mutex> lock(mutex_);
  return ops_registry_.registerOps(std::string(name), std::move(factory));
}

std::unique_ptr<tf::ops::behavior>
OpsManager::createBehavior(std::string_view name,
                           const tf::ops::config &config) {
  const std::string type_name(name);

  OpsRegistry::OpsFactory factory;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    factory = ops_registry_.factory(type_name);
  }

  if (!factory) {
    LOG(ERROR) << "Unknown ops type '" << type_name << "'.\n";
    return nullptr;
  }

  // Factory code is user-provided, so it must not run under mutex_.
  std::unique_ptr<tf::ops::behavior> created(factory(config));
  if (!created) {
    LOG(ERROR) << "Factory for ops '" << type_name << "' returned no ops.\n";
    return nullptr;
  }

  // Store config before validation so both built-ins and custom ops can read it.
  created->setConfig(config);
  created->configure(created->getConfig());
  return created;
}
