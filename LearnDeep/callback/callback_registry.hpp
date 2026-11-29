#ifndef _LEARNDEEP_CALLBACK_REGISTRY_
#define _LEARNDEEP_CALLBACK_REGISTRY_

#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#include <api/tensor.h>

// Internal registry behind tf::callback::registerBehavior(). It stores public
// behavior factories only, so no framework-internal callback ABI is exposed.
class CallbackRegistry {
public:
  using CallbackFactory =
      std::function<std::unique_ptr<tf::callback::behavior>(
          const tf::callback::config &)>;

  bool registerCallback(const std::string &callback_type,
                        CallbackFactory factory);

  std::unique_ptr<tf::callback::behavior>
  create(const std::string &callback_type,
         const tf::callback::config &config) const;

  bool contains(const std::string &callback_type) const;

private:
  std::unordered_set<std::string> callback_names_;
  std::unordered_map<std::string, CallbackFactory> callback_factories_;
};

#endif // _LEARNDEEP_CALLBACK_REGISTRY_
