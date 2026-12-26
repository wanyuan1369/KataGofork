#pragma once
// State bridge only. Referee structs are extracted from the verified C source
// at build time; there is no second implementation of the physics.
#include "referee_layout.h"
#include "referee_types.hpp"
#include <array>
#include <cmath>
#include <stdexcept>

namespace KataTank {
struct Action {
  double move, turn;
  int fire, tankType; // -1 = no change; type indices from vendor wrapper
};
inline bool valid(const Action& a) {
  return std::isfinite(a.move) && std::isfinite(a.turn) &&
    a.move >= -1 && a.move <= 1 && a.turn >= -1 && a.turn <= 1 &&
    (a.fire == 0 || a.fire == 1) && a.tankType >= -1 && a.tankType < 6;
}
class State {
 public:
  MatchState physics;
  std::array<int, MAX_TANKS> changes{};
  State(const MatchState& s, const int* remaining) : physics(s) {
    if(s.nTanks != 2 && s.nTanks != 4 && s.nTanks != 6)
      throw std::invalid_argument("player count");
    for(int i=0;i<s.nTanks;i++) {
      if(remaining[i]<0 || remaining[i]>1) throw std::invalid_argument("changes");
      changes[i]=remaining[i];
    }
  }
  bool terminal() const {
    int alive=0;
    for(int i=0;i<physics.nTanks;i++) alive+=physics.tanks[i].alive!=0;
    return physics.tick>=physics.maxTick || alive<=1;
  }
  bool advance(const Action* actions, int count) {
    if(terminal() || count!=physics.nTanks) throw std::invalid_argument("terminal or wrong action count");
    for(int i=0;i<count;i++)
      if(physics.tanks[i].alive && !valid(actions[i])) throw std::invalid_argument("invalid search action");
    for(int i=0;i<count;i++) {
      Tank& t=physics.tanks[i];
      if(!t.alive) continue;
      const Action& a=actions[i];
      if(physics.tick<60 && changes[i]>0 && a.tankType>=0 && a.tankType!=t.tankType) {
        const auto& spec=TYPE_SPECS[a.tankType];
        t.tankType=a.tankType;
        t.moveSpeed=spec.moveSpeed;
        t.turnSpeed=spec.turnSpeed;
        t.bulletSpeed=spec.bulletSpeed;
        t.maxBullets=spec.capacity;
        t.maxHp=t.hp=spec.hp;
        --changes[i];
      }
      t.mv=a.move; t.tn=a.turn; t.fire=a.fire;
    }
    step_n_frames(&physics,4);
    return terminal();
  }
};
}
