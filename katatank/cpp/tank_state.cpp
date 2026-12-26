#include "tank_state.hpp"
#include <cstring>
#include <cstddef>
using KataTank::State;
using KataTank::Action;

// Test/interop surface: copy in/out exact referee state. Native C++ search
// can use State directly without ctypes, Python or any agent callbacks.
extern "C" std::size_t katatank_state_size() { return sizeof(MatchState); }
extern "C" int katatank_advance(void* raw, std::size_t size, int* changes,
                                const Action* actions, int count) {
  if(!raw || !changes || !actions || size!=sizeof(MatchState)) return -1;
  try {
    MatchState in;
    std::memcpy(&in,raw,sizeof(in));
    if(in.nTanks!=count) return -1;
    State state(in,changes);
    const bool ended=state.advance(actions,count);
    std::memcpy(raw,&state.physics,sizeof(in));
    for(int i=0;i<count;i++) changes[i]=state.changes[i];
    return ended?1:0;
  } catch(...) { return -1; }
}
