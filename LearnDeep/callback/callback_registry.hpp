#ifndef _LEARNDEEP_CALLBACK_REGISTRY_
#define _LEARNDEEP_CALLBACK_REGISTRY_

#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#include <api/tensor.h>

// Internal registry behind tf::callback::registerBehavior(). It stores public
// behavior factories only; CallbackManager owns the objects they return.
class CallbackRegistry {
public:
  using CallbackFactory = tf::callback::behavior_factory;

  bool registerCallback(const std::string &callback_type,
                        CallbackFactory factory);

  // Returns a copy so the caller can invoke the factory without holding a
  // registry lock. An empty factory means the type is not registered.
  CallbackFactory factory(const std::string &callback_type) const;

  bool contains(const std::string &callback_type) const;

private:
  std::unordered_set<std::string> callback_names_;
  std::unordered_map<std::string, CallbackFactory> callback_factories_;
};

#endif // _LEARNDEEP_CALLBACK_REGISTRY_
