#include "callback_manager.hpp"

#include <absl/log/log.h>

#include <string>
#include <utility>

CallbackManager &CallbackManager::instance() {
  // Deliberately process-lifetime: callback history owns tf::tensor snapshots,
  // whose destructors touch tensor_api globals. Letting the manager destruct
  // during static teardown can run after those globals are already gone.
  static CallbackManager *manager = new CallbackManager;
  return *manager;
}

bool CallbackManager::registerBehavior(std::string_view name,
                                       tf::callback::behavior_factory factory) {
  std::lock_guard<std::mutex> lock(mutex_);
  return callback_registry_.registerCallback(std::string(name),
                                             std::move(factory));
}

tf::callback::callback_id
CallbackManager::create(std::string_view name,
                        const tf::callback::config &config) {
  const std::string type_name(name);

  CallbackRegistry::CallbackFactory factory;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    factory = callback_registry_.factory(type_name);
  }
  if (!factory) {
    LOG(ERROR) << "Unknown callback type '" << type_name << "'.\n";
    return tf::callback::invalid_callback_id;
  }

  // Factory code is user-provided, so it must not run under mutex_.
  tf::callback::behavior *created = factory(config);
  if (!created) {
    LOG(ERROR) << "Factory for callback '" << type_name
               << "' returned no callback.\n";
    return tf::callback::invalid_callback_id;
  }

  {
    std::lock_guard<std::mutex> lock(mutex_);
    const Id id = next_id_++;
    live_.insert_or_assign(id, std::unique_ptr<tf::callback::behavior>(created));
    return id;
  }
}

tf::callback::behavior *CallbackManager::find(Id id) const {
  if (id == tf::callback::invalid_callback_id)
    return nullptr;

  // The lock protects the lookup only. There is no runtime erase path, so the
  // returned behavior outlives the unlocked call into user code.
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = live_.find(id);
  return it == live_.end() ? nullptr : it->second.get();
}

bool CallbackManager::contains(Id id) const { return find(id) != nullptr; }

bool CallbackManager::callOnTrainingBegin(
    Id id, const tf::callback::context &ctx) const {
  if (tf::callback::behavior *impl = find(id))
    return impl->callOnTrainingBegin(ctx);
  return true;
}

void CallbackManager::callOnTrainingEnd(Id id) const {
  if (tf::callback::behavior *impl = find(id))
    impl->callOnTrainingEnd();
}

void CallbackManager::callOnEpochBegin(Id id) const {
  if (tf::callback::behavior *impl = find(id))
    impl->callOnEpochBegin();
}

void CallbackManager::callOnEpochEnd(Id id) const {
  if (tf::callback::behavior *impl = find(id))
    impl->callOnEpochEnd();
}

void CallbackManager::callOnBatchBegin(Id id, unsigned const epoch_no) const {
  if (tf::callback::behavior *impl = find(id))
    impl->callOnBatchBegin(epoch_no);
}

void CallbackManager::callOnBatchEnd(Id id, unsigned const epoch_no) const {
  if (tf::callback::behavior *impl = find(id))
    impl->callOnBatchEnd(epoch_no);
}

bool CallbackManager::stopEpoch(Id id) const {
  if (tf::callback::behavior *impl = find(id))
    return impl->stopEpoch();
  return false;
}
