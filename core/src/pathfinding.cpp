#include "sf/pathfinding.h"

#include <algorithm>

namespace sf {

void Pathfinder::bind(const GameMap* map) {
    map_ = map;
    size_t n = static_cast<size_t>(map->width()) * map->height();
    g_.assign(n, 0.0f);
    parent_.assign(n, -1);
    stamp_.assign(n, 0);
    closed_.assign(n, 0);
    cur_stamp_ = 0;
}

bool Pathfinder::find_path(Vec2 start, Vec2 goal, MoveClass mc, std::vector<Vec2>& out) {
    out.clear();
    const GameMap& m = *map_;
    start = m.nearest_passable(start, mc);
    goal = m.nearest_passable(goal, mc, 20);
    int sx = m.cell_x(start.x), sy = m.cell_y(start.y);
    int gx = m.cell_x(goal.x), gy = m.cell_y(goal.y);
    if (!m.in_bounds(sx, sy) || !m.in_bounds(gx, gy) || !m.passable(gx, gy, mc)) return false;

    // Short hop with a clear line: no search needed.
    if (m.line_passable(start, goal, mc)) {
        out.push_back(goal);
        return true;
    }

    if (++cur_stamp_ == 0) {  // stamp wrapped: reset
        std::fill(stamp_.begin(), stamp_.end(), 0);
        cur_stamp_ = 1;
    }
    const int W = m.width();
    const int start_idx = m.idx(sx, sy), goal_idx = m.idx(gx, gy);
    constexpr float kMaxSpeed = 1.35f;  // fastest terrain multiplier: keeps heuristic admissible
    auto heuristic = [&](int cx, int cy) {
        float dx = std::fabs(static_cast<float>(cx - gx)), dy = std::fabs(static_cast<float>(cy - gy));
        return ((dx + dy) + (1.41421356f - 2.0f) * std::min(dx, dy)) / kMaxSpeed;
    };
    auto heap_cmp = [](const HeapNode& a, const HeapNode& b) { return a.f > b.f; };

    heap_.clear();
    stamp_[start_idx] = cur_stamp_;
    g_[start_idx] = 0.0f;
    parent_[start_idx] = -1;
    closed_[start_idx] = 0;
    heap_.push_back({heuristic(sx, sy), start_idx});

    static const int kDx[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    static const int kDy[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    static const float kCost[8] = {1, 1, 1, 1, 1.41421356f, 1.41421356f, 1.41421356f, 1.41421356f};

    bool found = false;
    while (!heap_.empty()) {
        std::pop_heap(heap_.begin(), heap_.end(), heap_cmp);
        HeapNode cur = heap_.back();
        heap_.pop_back();
        if (closed_[cur.idx] && stamp_[cur.idx] == cur_stamp_) continue;
        closed_[cur.idx] = 1;
        ++total_expansions_;
        if (cur.idx == goal_idx) { found = true; break; }
        int cx = cur.idx % W, cy = cur.idx / W;
        for (int k = 0; k < 8; ++k) {
            int nx = cx + kDx[k], ny = cy + kDy[k];
            if (!m.in_bounds(nx, ny)) continue;
            float sp = m.speed_mult(nx, ny, mc);
            if (sp <= 0.0f) continue;
            // No corner cutting on diagonals.
            if (k >= 4 && (!m.passable(cx + kDx[k], cy, mc) || !m.passable(cx, cy + kDy[k], mc))) continue;
            int nidx = m.idx(nx, ny);
            float ng = g_[cur.idx] + kCost[k] / sp;
            if (stamp_[nidx] == cur_stamp_) {
                if (closed_[nidx] || ng >= g_[nidx]) continue;
            } else {
                stamp_[nidx] = cur_stamp_;
                closed_[nidx] = 0;
            }
            g_[nidx] = ng;
            parent_[nidx] = cur.idx;
            heap_.push_back({ng + heuristic(nx, ny), nidx});
            std::push_heap(heap_.begin(), heap_.end(), heap_cmp);
        }
    }
    if (!found) return false;

    for (int i = goal_idx; i != start_idx && i >= 0; i = parent_[i]) out.push_back(m.cell_center(i % W, i / W));
    std::reverse(out.begin(), out.end());
    if (!out.empty()) out.back() = goal;  // exact goal rather than its cell centre
    smooth(start, out, mc);
    return true;
}

void Pathfinder::smooth(Vec2 start, std::vector<Vec2>& pts, MoveClass mc) const {
    if (pts.size() < 2) return;
    std::vector<Vec2> res;
    res.reserve(pts.size());
    Vec2 anchor = start;
    size_t i = 0;
    constexpr size_t kLookahead = 40;
    while (i < pts.size()) {
        size_t best = i;
        size_t limit = std::min(pts.size(), i + kLookahead);
        for (size_t j = i + 1; j < limit; ++j) {
            if (map_->line_passable(anchor, pts[j], mc)) best = j;
        }
        res.push_back(pts[best]);
        anchor = pts[best];
        i = best + 1;
    }
    pts.swap(res);
}

}  // namespace sf
