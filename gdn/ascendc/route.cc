// Both generated launchers have six addresses, num_batches, then the same
// trailing arguments. Select once per invocation, before computing the grid.
#include <cstdint>

template <class Entry, class Address, class... Tail>
static auto launch_gdn(Entry live, Entry decode, Address w, Address a, Address b,
                       Address d, Address g, Address beta, int rows, Tail... tail) {
  auto launch = rows == 1 ? decode : live;
  return launch(w, a, b, d, g, beta, rows, tail...);
}

// The synchronous CPU bridge passes a counter buffer in place of the device
// launcher's scalar options and stream. Bind only code, never request data.
using Replay = int (*)(void *, void *, void *, void *, void *, void *, int, uint64_t *);
static Replay live, decode;

extern "C" bool bind_replays(Replay original, Replay single) {
  if (live || !original || !single || original == single)
    return false;
  live = original;
  decode = single;
  return true;
}

extern "C" int route(void *w, void *a, void *b, void *d, void *g, void *beta,
                     int rows, uint64_t *counters) {
  return launch_gdn(live, decode, w, a, b, d, g, beta, rows, counters);
}
