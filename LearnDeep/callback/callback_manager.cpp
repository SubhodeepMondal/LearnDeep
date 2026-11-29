#include "callback_manager.hpp"

#include <utility>

CallbackManager &CallbackManager::instance() {
  static CallbackManager *manager = new CallbackManager;
  return *manager;
}

bool CallbackManager::registerCallback(
    std::string_view name, CallbackRegistry::CallbackFactory factory) {
  return callback_registry_.registerCallback(std::string(name),
                                             std::move(factory));
}

tf::callback::callback_id
CallbackManager::create(std::string_view name,
                        const tf::callback::config &config) {
  std::unique_ptr<tf::callback::behavior> created =
      callback_registry_.create(std::string(name), config);
  if (!created)
    return tf::callback::invalid_callback_id;

  const tf::callback::callback_id id = next_id_.fetch_add(1);
  CallbackHandle handle(std::move(created));
  live_callbacks_.insert_or_assign(id, handle);
  return id;
}

CallbackManager::CallbackHandle
CallbackManager::getCallback(tf::callback::callback_id id) const {
  if (id == tf::callback::invalid_callback_id)
    return nullptr;

  auto it = live_callbacks_.find(id);
  if (it == live_callbacks_.end())
    return nullptr;

  return it->second;
}

bool CallbackManager::contains(tf::callback::callback_id id) const {
  return static_cast<bool>(getCallback(id));
}
