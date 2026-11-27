#pragma once
// Grid A* with terrain costs + string-pulling smoothing.
// v1 is per-unit; group flow fields come later (same interface: goal -> waypoints).
#include <cstdint>
#include <vector>

#include "sf/map.h"

namespace sf {

class Pathfinder {
public:
    void bind(const GameMap* map);
    // Returns false if no path exists. `out` receives world-space waypoints (excluding start).
    bool find_path(Vec2 start, Vec2 goal, MoveClass mc, std::vector<Vec2>& out);

    uint64_t total_expansions() const { return total_expansions_; }

private:
    void smooth(Vec2 start, std::vector<Vec2>& pts, MoveClass mc) const;

    const GameMap* map_ = nullptr;
    std::vector<float> g_;
    std::vector<int32_t> parent_;
    std::vector<uint32_t> stamp_;   // generation stamp: avoids clearing arrays each search
    std::vector<uint8_t> closed_;
    uint32_t cur_stamp_ = 0;
    struct HeapNode { float f; int32_t idx; };
    std::vector<HeapNode> heap_;
    uint64_t total_expansions_ = 0;
};

}  // namespace sf
