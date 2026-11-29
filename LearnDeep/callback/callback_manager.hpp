#ifndef _LEARNDEEP_CALLBACK_MANAGER_
#define _LEARNDEEP_CALLBACK_MANAGER_

#include <cstdint>
#include <memory>
#include <mutex>
#include <string_view>
#include <unordered_map>

#include <api/tensor.h>

#include "callback_registry.hpp"

// Owns constructed callback behaviors, resolves stable public ids, and is the
// single dispatcher for every callback hook called through the public API.
class CallbackManager {
public:
  using Id = tf::callback::callback_id;

  static CallbackManager &instance();

  bool registerBehavior(std::string_view name,
                        tf::callback::behavior_factory factory);

  Id create(std::string_view name,
            const tf::callback::config &config = {});

  tf::callback::behavior *find(Id id) const;
  bool contains(Id id) const;

  bool callOnTrainingBegin(Id id, const tf::callback::context &ctx) const;
  void callOnTrainingEnd(Id id) const;
  void callOnEpochBegin(Id id) const;
  void callOnEpochEnd(Id id) const;
  void callOnBatchBegin(Id id, unsigned const epoch_no) const;
  void callOnBatchEnd(Id id, unsigned const epoch_no) const;
  bool stopEpoch(Id id) const;

private:
  CallbackManager() = default;

  // Guards registry lookup/insertion, id allocation, and live_ access.
  // Hook dispatch takes this lock only to resolve the behavior pointer; it is
  // released before calling user code.
  mutable std::mutex mutex_;
  CallbackRegistry callback_registry_;
  Id next_id_{1};

  // No runtime erase path exists, so a resolved behavior pointer stays alive
  // for the duration of a hook call.
  std::unordered_map<Id, std::unique_ptr<tf::callback::behavior>> live_;
};

#endif // _LEARNDEEP_CALLBACK_MANAGER_
