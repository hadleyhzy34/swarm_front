#pragma once
// CrowdAnimator: per-instance animation state for GPU-skinned MultiMesh units.
//
// Each instance has a transform, a current clip (+ time), an optional previous clip it is
// crossfading from, and 24 variant bits. build_buffer() writes the MultiMesh buffer
// (TRANSFORM_3D + custom data, no colours: 16 floats/instance):
//   CUSTOM.x = current clip frame position (absolute texture row + fraction)
//   CUSTOM.y = previous clip frame position
//   CUSTOM.z = weight of the previous clip (crossfade, 0 = none)
//   CUSTOM.w = variant bits  [0..7 part toggles | 8..11 cloth tint | 12..15 wear |
//                             16..18 skin tone | 19 team]
// The shader (unit_skinned.gdshader) does the skinning and variation on the GPU.
#include <cstdint>
#include <unordered_map>
#include <vector>

#include <godot_cpp/classes/ref_counted.hpp>
#include <godot_cpp/variant/array.hpp>
#include <godot_cpp/variant/packed_float32_array.hpp>
#include <godot_cpp/variant/packed_string_array.hpp>

namespace godot {

class CrowdAnimator : public RefCounted {
    GDCLASS(CrowdAnimator, RefCounted)

public:
    // Logical animation states the simulation drives. Each unit type maps them to its own clip
    // names (data/units/<key>.json visual.anims); SkinnedCrowd fills the table with fallbacks.
    enum AnimState : int {
        ST_IDLE, ST_WALK, ST_RUN, ST_READY, ST_AIM, ST_FIRE, ST_STOW,
        ST_CROUCH_ENTER, ST_CROUCH_IDLE, ST_CROUCH_FIRE, ST_CROUCH_EXIT,
        ST_PRONE_ENTER, ST_PRONE_IDLE, ST_PRONE_FIRE, ST_PRONE_EXIT,
        ST_DEATH, ST_DEATH_UNARMED, ST_DEATH_PRONE, ST_COUNT
    };

    struct Clip {
        String name;
        int start = 0;
        int frames = 1;
        float fps = 30.0f;
        bool loop = false;
    };
    struct Inst {
        bool active = false;
        int64_t key = -1;     // external id (e.g. sim UnitId) when keyed; -1 = free-standing
        bool seen = false;    // keyed sync bookkeeping
        float x = 0, y = 0, z = 0, heading = 0, scale = 1;
        float speed = 0, turn = 0;  // optional self-propulsion (demo crowds)
        int clip = -1;
        float t = 0, rate = 1;
        int prev_clip = -1;
        float prev_t = 0, prev_rate = 1;
        float fade = 0, fade_len = 0;
        uint32_t variant = 0;
        float life = -1;      // >= 0: corpse/one-shot lifetime; sinks and frees at 0
        float last_cooldown = 0;
        float last_x = 0, last_z = 0;  // for velocity-based facing
        int lstate = -1;      // current logical AnimState
        int death_clip = -1;  // clip to play if this unit dies now (-1 = freeze the current pose)
    };

    // ---- logical state table ----
    void set_state_clip(int64_t state, int64_t clip, double authored_speed);
    int state_clip(int st) const { return st >= 0 && st < ST_COUNT ? state_clip_[st] : -1; }
    float state_speed(int st) const { return st >= 0 && st < ST_COUNT ? state_speed_[st] : 0.0f; }
    float clip_duration(int clip) const;
    bool clip_done(const Inst& in) const;
    // Switch an instance to a logical state (restarts one-shot clips when the state changes).
    void enter_state(Inst& in, int st, float crossfade, float rate);

    CrowdAnimator() {
        for (int& c : state_clip_) c = -1;
    }

    // ---- script API ----
    void set_clips(const Array& clips);  // [{name, start, frames, fps, loop}]
    int64_t find_clip(const String& name) const;
    void set_part_names(const PackedStringArray& names);
    int64_t part_bit(const String& name) const;  // variant bit for a part name, -1 if missing
    // Fixed loadout: the parts every instance shows (one crowd per unit type).
    void set_default_parts(int64_t mask) { default_parts_ = static_cast<uint32_t>(mask); }
    int64_t get_default_parts() const { return default_parts_; }
    // Ground speed (m/s, at drawn scale) the "move" clip is authored for: playback rate = speed / this.
    void set_move_speed(double v) { move_speed_ = static_cast<float>(v); }
    double get_move_speed() const { return move_speed_; }

    int64_t add_instance(Vector3 pos, double heading, double scale, int64_t variant);
    void remove_instance(int64_t i);
    void clear();
    void set_transform(int64_t i, Vector3 pos, double heading);
    void set_motion(int64_t i, double speed, double turn_rate);
    void set_variant(int64_t i, int64_t bits);
    int64_t get_variant(int64_t i) const;
    void set_life(int64_t i, double seconds);
    void play(int64_t i, int64_t clip, double crossfade, bool restart, double rate, double time_offset);
    int64_t get_clip(int64_t i) const;
    void advance(double dt);
    PackedFloat32Array build_buffer() const;
    // Frustum-culls instances and splits them into LOD bands by camera distance.
    // Returns one buffer per LOD (lod_distances.size() + 1 entries).
    Array build_lod_buffers(Vector3 camera_pos, const Array& frustum_planes, const PackedFloat32Array& lod_distances,
                            double cull_radius);
    int64_t get_visible_count() const { return visible_; }
    void set_global_scale(double s) { global_scale_ = static_cast<float>(s); }
    int64_t get_active_count() const { return active_; }
    int64_t get_capacity() const { return static_cast<int64_t>(inst_.size()); }

    // ---- C++ API used by SimWorld for keyed sync with simulation units ----
    int acquire_keyed(int64_t key, bool& created);
    void begin_sync();
    // Unseen keyed instances: if is_dead(key) -> become a corpse playing `death_clip` for
    // `corpse_life` seconds; otherwise (e.g. went into fog) they are released.
    // Unseen keyed instances: if is_dead(key) -> become a corpse playing its death_clip (or
    // freezing its pose) for `corpse_life` seconds; otherwise (e.g. went into fog) released.
    template <typename F>
    void end_sync(F&& is_dead, float corpse_life);
    Inst& inst(int i) { return inst_[static_cast<size_t>(i)]; }
    void play_internal(Inst& in, int clip, float crossfade, bool restart, float rate, float offset);

protected:
    static void _bind_methods();

private:
    float frame_pos(int clip, float t) const;
    void write_instance(const Inst& in, float* o) const;
    void release(int i);

    std::vector<Clip> clips_;
    std::vector<String> parts_;
    std::vector<Inst> inst_;
    std::vector<int> free_;
    std::unordered_map<int64_t, int> keyed_;
    int64_t active_ = 0;
    int64_t visible_ = 0;
    uint32_t default_parts_ = 0;
    float move_speed_ = 3.0f;
    int state_clip_[ST_COUNT];
    float state_speed_[ST_COUNT] = {};
    float global_scale_ = 1.0f;
};

template <typename F>
void CrowdAnimator::end_sync(F&& is_dead, float corpse_life) {
    for (auto it = keyed_.begin(); it != keyed_.end();) {
        Inst& in = inst_[static_cast<size_t>(it->second)];
        if (in.seen) { ++it; continue; }
        int idx = it->second;
        it = keyed_.erase(it);
        if (is_dead(in.key)) {
            in.key = -1;
            in.life = corpse_life;
            in.speed = 0;
            if (in.death_clip >= 0) play_internal(in, in.death_clip, 0.1f, true, 1.0f, 0.0f);
            else in.rate = 0.0f;  // no suitable death clip (e.g. prone): keep the pose
        } else {
            release(idx);
        }
    }
}

}  // namespace godot
