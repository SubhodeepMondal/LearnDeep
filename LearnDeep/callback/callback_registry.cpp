#include "callback_registry.hpp"

#include <absl/log/log.h>

#include <utility>

bool CallbackRegistry::registerCallback(const std::string &callback_type,
                                        CallbackFactory factory) {
  if (callback_type.empty() || !factory) {
    LOG(ERROR) << "Cannot register a callback with an empty name or factory.\n";
    return false;
  }

  if (!callback_names_.insert(callback_type).second) {
    LOG(ERROR) << "Callback '" << callback_type << "' is already registered.\n";
    return false;
  }

  callback_factories_.insert_or_assign(callback_type, std::move(factory));
  return true;
}

std::unique_ptr<tf::callback::behavior>
CallbackRegistry::create(const std::string &callback_type,
                         const tf::callback::config &config) const {
  auto it = callback_factories_.find(callback_type);
  if (it == callback_factories_.end()) {
    LOG(ERROR) << "Unknown callback type '" << callback_type << "'.\n";
    return nullptr;
  }

  std::unique_ptr<tf::callback::behavior> created = it->second(config);
  if (!created)
    LOG(ERROR) << "Factory for callback '" << callback_type
               << "' returned no callback.\n";
  return created;
}

bool CallbackRegistry::contains(const std::string &callback_type) const {
  return callback_factories_.count(callback_type) != 0;
}
