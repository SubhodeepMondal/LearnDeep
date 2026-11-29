// Out-of-framework test: only <api/tensor.h> and the built framework
// libraries are used. No framework-internal callback header is included.
#include <api/tensor.h>

#include <iostream>
#include <string>
#include <string_view>

extern "C" void ld_custom_callbacks_load();

namespace {

int failures = 0;

void check(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAILED: " << message << '\n';
    ++failures;
  }
}

} // namespace

int main() {
  ld_custom_callbacks_load();

  tf::callback::config config;
  config.set(std::string("max_epochs"), 2u);

  tf::callback::callback limiter("custom_epoch_limiter", config);
  check(limiter.valid(), "out-of-tree callback registered through public API");
  check(limiter.id() != tf::callback::invalid_callback_id,
        "callback has a stable, non-invalid id");
  check(!limiter.stop_epoch(), "callback starts without stopping");

  limiter.call_on_epoch_end();
  check(!limiter.stop_epoch(), "patience not reached after one epoch");

  limiter.call_on_epoch_end();
  check(limiter.stop_epoch(), "callback stops after configured epochs");

  const tf::callback::callback by_id =
      tf::callback::callback::from_id(limiter.id());
  check(by_id.valid() && by_id.id() == limiter.id(),
        "callback resolves through its public id");
  check(by_id.stop_epoch(), "resolved handle shares the callback state");

  const tf::callback::callback missing("no_such_custom_callback");
  check(!missing.valid(), "unknown callback type yields an inert handle");
  check(!tf::callback::callback::from_id(missing.id()).valid(),
        "unknown callback ids never resolve");

  return failures == 0 ? 0 : 1;
}
