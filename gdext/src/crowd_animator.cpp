#include "crowd_animator.h"

#include <cmath>

#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/dictionary.hpp>

namespace godot {

void CrowdAnimator::set_clips(const Array& clips) {
    clips_.clear();
    for (int64_t i = 0; i < clips.size(); ++i) {
        Dictionary d = clips[i];
        Clip c;
        c.name = d.get("name", "");
        c.start = static_cast<int>(static_cast<int64_t>(d.get("start", 0)));
        c.frames = static_cast<int>(static_cast<int64_t>(d.get("frames", 1)));
        c.fps = static_cast<float>(static_cast<double>(d.get("fps", 30.0)));
        c.loop = d.get("loop", false);
        clips_.push_back(c);
    }
}

int64_t CrowdAnimator::find_clip(const String& name) const {
    for (size_t i = 0; i < clips_.size(); ++i)
        if (clips_[i].name == name) return static_cast<int64_t>(i);
    return -1;
}

void CrowdAnimator::set_part_names(const PackedStringArray& names) {
    parts_.clear();
    for (int64_t i = 0; i < names.size(); ++i) parts_.push_back(names[i]);
}

int64_t CrowdAnimator::part_bit(const String& name) const {
    for (size_t i = 1; i < parts_.size(); ++i)
        if (parts_[i] == name) return static_cast<int64_t>(i - 1);
    return -1;
}

int64_t CrowdAnimator::add_instance(Vector3 pos, double heading, double scale, int64_t variant) {
    int i;
    if (!free_.empty()) {
        i = free_.back();
        free_.pop_back();
    } else {
        i = static_cast<int>(inst_.size());
        inst_.emplace_back();
    }
    Inst& in = inst_[static_cast<size_t>(i)];
    in = Inst{};
    in.active = true;
    in.x = pos.x; in.y = pos.y; in.z = pos.z;
    in.heading = static_cast<float>(heading);
    in.scale = static_cast<float>(scale);
    in.variant = static_cast<uint32_t>(variant);
    ++active_;
    return i;
}

void CrowdAnimator::release(int i) {
    Inst& in = inst_[static_cast<size_t>(i)];
    if (!in.active) return;
    in.active = false;
    in.key = -1;
    free_.push_back(i);
    --active_;
}

void CrowdAnimator::remove_instance(int64_t i) {
    if (i < 0 || i >= static_cast<int64_t>(inst_.size())) return;
    if (inst_[static_cast<size_t>(i)].key >= 0) keyed_.erase(inst_[static_cast<size_t>(i)].key);
    release(static_cast<int>(i));
}

void CrowdAnimator::clear() {
    inst_.clear();
    free_.clear();
    keyed_.clear();
    active_ = 0;
}

#define SF_INST_OR_RETURN(i, ...)                                         \
    if ((i) < 0 || (i) >= static_cast<int64_t>(inst_.size())) return __VA_ARGS__; \
    Inst& in = inst_[static_cast<size_t>(i)];

void CrowdAnimator::set_transform(int64_t i, Vector3 pos, double heading) {
    SF_INST_OR_RETURN(i)
    in.x = pos.x; in.y = pos.y; in.z = pos.z;
    in.heading = static_cast<float>(heading);
}

void CrowdAnimator::set_motion(int64_t i, double speed, double turn_rate) {
    SF_INST_OR_RETURN(i)
    in.speed = static_cast<float>(speed);
    in.turn = static_cast<float>(turn_rate);
}

void CrowdAnimator::set_variant(int64_t i, int64_t bits) {
    SF_INST_OR_RETURN(i)
    in.variant = static_cast<uint32_t>(bits);
}

int64_t CrowdAnimator::get_variant(int64_t i) const {
    if (i < 0 || i >= static_cast<int64_t>(inst_.size())) return 0;
    return inst_[static_cast<size_t>(i)].variant;
}

void CrowdAnimator::set_life(int64_t i, double seconds) {
    SF_INST_OR_RETURN(i)
    in.life = static_cast<float>(seconds);
}

int64_t CrowdAnimator::get_clip(int64_t i) const {
    if (i < 0 || i >= static_cast<int64_t>(inst_.size())) return -1;
    return inst_[static_cast<size_t>(i)].clip;
}

void CrowdAnimator::play(int64_t i, int64_t clip, double crossfade, bool restart, double rate, double time_offset) {
    SF_INST_OR_RETURN(i)
    play_internal(in, static_cast<int>(clip), static_cast<float>(crossfade), restart, static_cast<float>(rate),
                  static_cast<float>(time_offset));
}

void CrowdAnimator::play_internal(Inst& in, int clip, float crossfade, bool restart, float rate, float offset) {
    if (clip < 0 || clip >= static_cast<int>(clips_.size())) return;
    if (clip == in.clip && !restart) {
        in.rate = rate;
        return;
    }
    if (in.clip >= 0 && crossfade > 0.0f) {
        in.prev_clip = in.clip;
        in.prev_t = in.t;
        in.prev_rate = in.rate;
        in.fade = 0.0f;
        in.fade_len = crossfade;
    } else {
        in.prev_clip = -1;
    }
    in.clip = clip;
    in.t = offset;
    in.rate = rate;
}

void CrowdAnimator::set_state_clip(int64_t state, int64_t clip, double authored_speed) {
    if (state < 0 || state >= ST_COUNT) return;
    state_clip_[state] = clip >= 0 && clip < static_cast<int64_t>(clips_.size()) ? static_cast<int>(clip) : -1;
    state_speed_[state] = static_cast<float>(authored_speed);
}

float CrowdAnimator::clip_duration(int clip) const {
    if (clip < 0 || clip >= static_cast<int>(clips_.size())) return 0.0f;
    const Clip& c = clips_[static_cast<size_t>(clip)];
    return static_cast<float>(c.frames - 1) / c.fps;
}

bool CrowdAnimator::clip_done(const Inst& in) const {
    if (in.clip < 0) return true;
    const Clip& c = clips_[static_cast<size_t>(in.clip)];
    return !c.loop && in.t >= clip_duration(in.clip) - 0.02f;
}

void CrowdAnimator::enter_state(Inst& in, int st, float crossfade, float rate) {
    const int clip = state_clip(st);
    if (clip < 0) return;
    const bool changed = st != in.lstate;
    in.lstate = st;
    const bool one_shot = !clips_[static_cast<size_t>(clip)].loop;
    play_internal(in, clip, crossfade, changed && one_shot, rate, 0.0f);
}

void CrowdAnimator::advance(double dt_d) {
    const float dt = static_cast<float>(dt_d);
    for (size_t i = 0; i < inst_.size(); ++i) {
        Inst& in = inst_[i];
        if (!in.active) continue;
        in.t += dt * in.rate;
        if (in.prev_clip >= 0) {
            in.prev_t += dt * in.prev_rate;
            in.fade += dt;
            if (in.fade >= in.fade_len) in.prev_clip = -1;
        }
        if (in.speed != 0.0f || in.turn != 0.0f) {
            in.heading += in.turn * dt;
            in.x += std::cos(in.heading) * in.speed * dt;
            in.z += std::sin(in.heading) * in.speed * dt;
        }
        if (in.life >= 0.0f) {
            in.life -= dt;
            if (in.life < 4.0f) in.y -= 0.12f * dt;  // corpses sink into the ground before vanishing
            if (in.life <= 0.0f) release(static_cast<int>(i));
        }
    }
}

float CrowdAnimator::frame_pos(int clip, float t) const {
    if (clip < 0 || clip >= static_cast<int>(clips_.size())) return 0.0f;
    const Clip& c = clips_[static_cast<size_t>(clip)];
    float f = t * c.fps;
    float last = static_cast<float>(c.frames - 1);
    if (c.loop) {
        // Looping clips are baked with the first pose repeated at the end, so row+1 is
        // always valid and the wrap is seamless.
        f = std::fmod(f, last);
        if (f < 0.0f) f += last;
    } else {
        f = f < 0.0f ? 0.0f : (f > last - 0.001f ? last - 0.001f : f);
    }
    return static_cast<float>(c.start) + f;
}

void CrowdAnimator::write_instance(const Inst& in, float* o) const {
    const float k = in.scale * global_scale_;
    const float c = std::cos(in.heading) * k, s = std::sin(in.heading) * k;
    // Rows of the 3x4 transform; basis X = facing (c, 0, s), Y = up, Z = X x Y.
    o[0] = c; o[1] = 0; o[2] = -s; o[3] = in.x;
    o[4] = 0; o[5] = k; o[6] = 0;  o[7] = in.y;
    o[8] = s; o[9] = 0; o[10] = c; o[11] = in.z;
    o[12] = frame_pos(in.clip, in.t);
    const bool fading = in.prev_clip >= 0 && in.fade_len > 0.0f;
    o[13] = fading ? frame_pos(in.prev_clip, in.prev_t) : o[12];
    o[14] = fading ? 1.0f - in.fade / in.fade_len : 0.0f;
    o[15] = static_cast<float>(in.variant & 0xFFFFFFu);
}

PackedFloat32Array CrowdAnimator::build_buffer() const {
    PackedFloat32Array out;
    out.resize(active_ * 16);
    float* o = out.ptrw();
    for (const Inst& in : inst_) {
        if (!in.active) continue;
        write_instance(in, o);
        o += 16;
    }
    return out;
}

Array CrowdAnimator::build_lod_buffers(Vector3 cam, const Array& frustum, const PackedFloat32Array& dists, double cull_radius) {
    const int nl = static_cast<int>(dists.size()) + 1;
    std::vector<Plane> planes;
    for (int64_t i = 0; i < frustum.size(); ++i) planes.push_back(frustum[i]);
    std::vector<float> d2(static_cast<size_t>(nl - 1));
    for (int l = 0; l < nl - 1; ++l) d2[static_cast<size_t>(l)] = dists[l] * dists[l];
    const float r = static_cast<float>(cull_radius);

    std::vector<int8_t> lod_of(inst_.size(), -1);
    std::vector<int64_t> counts(static_cast<size_t>(nl), 0);
    for (size_t i = 0; i < inst_.size(); ++i) {
        const Inst& in = inst_[i];
        if (!in.active) continue;
        const Vector3 p(in.x, in.y + r * 0.5f, in.z);
        bool inside = true;
        for (const Plane& pl : planes) {
            if (pl.distance_to(p) > r) { inside = false; break; }
        }
        if (!inside) continue;
        const float dd = (p - cam).length_squared();
        int lod = 0;
        while (lod < nl - 1 && dd > d2[static_cast<size_t>(lod)]) ++lod;
        lod_of[i] = static_cast<int8_t>(lod);
        ++counts[static_cast<size_t>(lod)];
    }
    std::vector<PackedFloat32Array> bufs(static_cast<size_t>(nl));
    std::vector<float*> ptr(static_cast<size_t>(nl));
    visible_ = 0;
    for (int l = 0; l < nl; ++l) {
        bufs[static_cast<size_t>(l)].resize(counts[static_cast<size_t>(l)] * 16);
        ptr[static_cast<size_t>(l)] = bufs[static_cast<size_t>(l)].ptrw();
        visible_ += counts[static_cast<size_t>(l)];
    }
    for (size_t i = 0; i < inst_.size(); ++i) {
        if (lod_of[i] < 0) continue;
        float*& o = ptr[static_cast<size_t>(lod_of[i])];
        write_instance(inst_[i], o);
        o += 16;
    }
    Array out;
    for (auto& b : bufs) out.push_back(b);
    return out;
}

int CrowdAnimator::acquire_keyed(int64_t key, bool& created) {
    auto it = keyed_.find(key);
    if (it != keyed_.end()) {
        created = false;
        inst_[static_cast<size_t>(it->second)].seen = true;
        return it->second;
    }
    created = true;
    int i = static_cast<int>(add_instance(Vector3(), 0.0, 1.0, 0));
    inst_[static_cast<size_t>(i)].key = key;
    inst_[static_cast<size_t>(i)].seen = true;
    keyed_[key] = i;
    return i;
}

void CrowdAnimator::begin_sync() {
    for (auto& kv : keyed_) inst_[static_cast<size_t>(kv.second)].seen = false;
}

void CrowdAnimator::_bind_methods() {
    ClassDB::bind_method(D_METHOD("set_clips", "clips"), &CrowdAnimator::set_clips);
    ClassDB::bind_method(D_METHOD("find_clip", "name"), &CrowdAnimator::find_clip);
    ClassDB::bind_method(D_METHOD("set_part_names", "names"), &CrowdAnimator::set_part_names);
    ClassDB::bind_method(D_METHOD("part_bit", "name"), &CrowdAnimator::part_bit);
    ClassDB::bind_method(D_METHOD("set_state_clip", "state", "clip", "authored_speed"), &CrowdAnimator::set_state_clip);
    ClassDB::bind_method(D_METHOD("set_default_parts", "mask"), &CrowdAnimator::set_default_parts);
    ClassDB::bind_method(D_METHOD("get_default_parts"), &CrowdAnimator::get_default_parts);
    ClassDB::bind_method(D_METHOD("set_move_speed", "speed"), &CrowdAnimator::set_move_speed);
    ClassDB::bind_method(D_METHOD("get_move_speed"), &CrowdAnimator::get_move_speed);
    ClassDB::bind_method(D_METHOD("add_instance", "pos", "heading", "scale", "variant"), &CrowdAnimator::add_instance);
    ClassDB::bind_method(D_METHOD("remove_instance", "index"), &CrowdAnimator::remove_instance);
    ClassDB::bind_method(D_METHOD("clear"), &CrowdAnimator::clear);
    ClassDB::bind_method(D_METHOD("set_transform", "index", "pos", "heading"), &CrowdAnimator::set_transform);
    ClassDB::bind_method(D_METHOD("set_motion", "index", "speed", "turn_rate"), &CrowdAnimator::set_motion);
    ClassDB::bind_method(D_METHOD("set_variant", "index", "bits"), &CrowdAnimator::set_variant);
    ClassDB::bind_method(D_METHOD("get_variant", "index"), &CrowdAnimator::get_variant);
    ClassDB::bind_method(D_METHOD("set_life", "index", "seconds"), &CrowdAnimator::set_life);
    ClassDB::bind_method(D_METHOD("play", "index", "clip", "crossfade", "restart", "rate", "time_offset"), &CrowdAnimator::play,
                         DEFVAL(0.2), DEFVAL(false), DEFVAL(1.0), DEFVAL(0.0));
    ClassDB::bind_method(D_METHOD("get_clip", "index"), &CrowdAnimator::get_clip);
    ClassDB::bind_method(D_METHOD("advance", "dt"), &CrowdAnimator::advance);
    ClassDB::bind_method(D_METHOD("build_buffer"), &CrowdAnimator::build_buffer);
    ClassDB::bind_method(D_METHOD("build_lod_buffers", "camera_pos", "frustum_planes", "lod_distances", "cull_radius"),
                         &CrowdAnimator::build_lod_buffers);
    ClassDB::bind_method(D_METHOD("get_visible_count"), &CrowdAnimator::get_visible_count);
    ClassDB::bind_method(D_METHOD("set_global_scale", "scale"), &CrowdAnimator::set_global_scale);
    ClassDB::bind_method(D_METHOD("get_active_count"), &CrowdAnimator::get_active_count);
    ClassDB::bind_method(D_METHOD("get_capacity"), &CrowdAnimator::get_capacity);
}

}  // namespace godot
