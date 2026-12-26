// Isolated native bridge: use the ORIGINAL SearchNodeTable, MutexPool,
// Hash128 and SHA2 objects, not a substitute graph search algorithm.
#include "../../cpp/search/searchnodetable.h"
#include "../../cpp/core/sha2.h"
#include <atomic>
#include <memory>
#include <string>
#include <cstring>

// Isolated library only. This is not the complete upstream SearchNode.
// Never link this fixture into the full upstream search executable.
struct SearchNode {
  std::string exactKey;
  uint64_t id;
  SearchNode(const char* data,size_t size,uint64_t n):exactKey(data,size),id(n) {}
};
namespace {
struct Graph {
  SearchNodeTable table;
  std::atomic<uint64_t> next{1};
  explicit Graph(int power):table(power) {}
  ~Graph() {
    // Original table owns the lock pool, not the nodes. No concurrent
    // calls are allowed while destroying the bridge.
    for(auto& shard:table.entries)
      for(auto& item:shard) delete item.second;
  }
};
Hash128 keyHash(const void* data,size_t size) {
  uint64_t hash[4];
  SHA2::get256(static_cast<const uint8_t*>(data),size,hash);
  return Hash128(hash[0],hash[1]);
}
}
extern "C" void* kt_graph_create(int power) {
  if(power<0 || power>12) return nullptr;
  try {return new Graph(power);} catch(...) {return nullptr;}
}
extern "C" void kt_graph_delete(void* p) {delete static_cast<Graph*>(p);}
extern "C" int kt_graph_hash(const void* data,size_t size,uint64_t* out) {
  if(!data || !size || !out) return -1;
  auto h=keyHash(data,size);
  out[0]=h.hash0;out[1]=h.hash1;
  return 0;
}
extern "C" uint64_t kt_graph_intern(void* p,const void* data,size_t size) {
  if(!p || !data || !size) return 0;
  try {
    auto& g=*static_cast<Graph*>(p);
    Hash128 h=keyHash(data,size);
    uint32_t idx=g.table.getIndex(h.hash0);
    std::lock_guard<std::mutex> lock(g.table.mutexPool->getMutex(idx));
    auto& map=g.table.entries[idx];
    auto loc=map.lower_bound(h);
    if(loc!=map.end() && loc->first==h) {
      // Conservative collision check: fail closed, never merge unequal states.
      const auto& key=loc->second->exactKey;
      return key.size()==size && std::memcmp(key.data(),data,size)==0 ? loc->second->id : 0;
    }
    const auto id=g.next.fetch_add(1,std::memory_order_relaxed);
    auto node=std::make_unique<SearchNode>(static_cast<const char*>(data),size,id);
    map.insert(loc,std::make_pair(h,node.get()));
    node.release();
    return id;
  } catch(...) {return 0;}
}
