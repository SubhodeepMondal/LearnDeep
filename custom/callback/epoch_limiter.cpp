// Out-of-framework callback plugin: implements only the public behavior
// contract from <api/tensor.h> and self-registers through REGISTER_CALLBACK.

#include <api/tensor.h>

#include <memory>
#include <string>
#include <string_view>

namespace {

inline constexpr std::string_view kEpochLimiterType{"custom_epoch_limiter"};
inline constexpr std::string_view kMaxEpochs{"max_epochs"};

class EpochLimiter final : public tf::callback::behavior {
public:
  explicit EpochLimiter(const tf::callback::config &config) {
    const unsigned *max_epochs =
        config.getAs<unsigned>(std::string(kMaxEpochs));
    if (max_epochs)
      max_epochs_ = *max_epochs;
  }

  void callOnEpochEnd() override { ++completed_epochs_; }

  bool stopEpoch() override { return completed_epochs_ >= max_epochs_; }

private:
  unsigned completed_epochs_{0};
  unsigned max_epochs_{0};
};

REGISTER_CALLBACK(
    kEpochLimiterType,
    [](const tf::callback::config &config)
        -> std::unique_ptr<tf::callback::behavior> {
      return std::make_unique<EpochLimiter>(config);
    });

} // namespace

// Anchor used by tests so --as-needed linkers keep this plugin loaded.
extern "C" void ld_custom_callbacks_load() {}
