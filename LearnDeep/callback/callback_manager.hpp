#ifndef _LEARNDEEP_CALLBACK_MANAGER_
#define _LEARNDEEP_CALLBACK_MANAGER_

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>

#include <api/tensor.h>

#include "callback_registry.hpp"

// Owns constructed callback behaviors and hands out stable public ids. Registry
// ownership keeps built-in callbacks alive for the process lifetime, matching
// the factory-owned model used by layers, losses and optimizers.
class CallbackManager {
public:
  using CallbackHandle = std::shared_ptr<tf::callback::behavior>;

  static CallbackManager &instance();

  bool registerCallback(std::string_view name,
                        CallbackRegistry::CallbackFactory factory);

  tf::callback::callback_id create(
      std::string_view name, const tf::callback::config &config = {});

  CallbackHandle getCallback(tf::callback::callback_id id) const;
  bool contains(tf::callback::callback_id id) const;

private:
  CallbackManager() = default;

  CallbackRegistry callback_registry_;
  std::atomic<tf::callback::callback_id> next_id_{1};
  std::unordered_map<tf::callback::callback_id, CallbackHandle>
      live_callbacks_;
};

#endif // _LEARNDEEP_CALLBACK_MANAGER_
