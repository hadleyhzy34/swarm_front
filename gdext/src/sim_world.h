#pragma once
// Godot-facing wrapper around sf::Game. The simulation stays authoritative and headless;
// this class only (a) forwards player Commands in, and (b) exports bulk render data out
// as packed arrays (MultiMesh buffers, images) so GDScript never loops over the world.
#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/image.hpp>
#include <godot_cpp/classes/ref_counted.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/packed_float32_array.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/packed_int64_array.hpp>
#include <godot_cpp/variant/packed_string_array.hpp>
#include <godot_cpp/variant/packed_vector2_array.hpp>
#include <godot_cpp/variant/typed_array.hpp>

#include "crowd_animator.h"
#include "sf/game.h"

namespace godot {

class SimWorld : public RefCounted {
    GDCLASS(SimWorld, RefCounted)

public:
    static constexpr int kPlayerTeam = 0;

    // ---- lifecycle / time ----
    void new_game(int64_t seed, bool ai_opponent, bool default_roster);
    // ---- map (call BEFORE new_game; see docs/02_tutorials/02_MAPS.md) ----
    PackedStringArray set_map(const Dictionary& spec);  // returns errors; the map is only used if there are none
    void reset_map();                                  // back to the built-in river_crossing map
    PackedStringArray validate_map() const;            // problems with the current map (empty = playable)
    // ---- scenario setup (see docs/02_tutorials/01_SCENARIOS.md) ----
    void set_team_ai(int64_t team, bool enabled) { game_.set_ai(static_cast<int>(team), enabled); }
    void set_team_resources(int64_t team, double manpower, double fuel);
    Dictionary get_hq_frame(int64_t team) const;  // {pos: Vector2, forward: Vector2, right: Vector2}
    int64_t unit_type_from_name(const String& name) const;  // key or display name, -1 if unknown

    // ---- data-driven unit types & factions (call BEFORE new_game; see docs/02_tutorials/03_UNITS_AND_FACTIONS.md) ----
    void clear_unit_types() { sf::unit_registry().clear(); }
    void reset_unit_types_to_builtin() { sf::unit_registry().reset_to_builtin(); }
    int64_t register_unit_type(const String& key, const Dictionary& def);  // returns id (-1 on error)
    // {hq: "hq", roster: ["rifleman", ...], ai_build_order: [...]} (unit type keys)
    bool set_team_faction(int64_t team, const String& faction_key, const Dictionary& faction);
    PackedInt32Array get_team_roster(int64_t team) const;
    // Spawns `count` units in rows of `per_row` centred on `center`, facing `facing` (radians,
    // sim convention: 0 = +x, pi/2 = +z). Returns how many were placed.
    int64_t spawn_group(int64_t team, int64_t unit_type, int64_t count, Vector2 center, double facing,
                        int64_t per_row, double spacing);
    void finish_setup() { game_.world().refresh_visibility(); }
    int64_t advance(double delta);  // runs 0..N fixed ticks, returns how many
    double get_alpha() const { return accumulator_ / sf::kDt; }
    void set_paused(bool p) { paused_ = p; }
    bool is_paused() const { return paused_; }
    void set_time_scale(double s) { time_scale_ = s < 0.0 ? 0.0 : (s > 8.0 ? 8.0 : s); }
    double get_time_scale() const { return time_scale_; }
    int64_t get_tick() const { return static_cast<int64_t>(game_.world().tick_count()); }
    double get_game_time() const { return game_.world().game_time(); }
    int64_t get_winner() const { return game_.world().winner(); }
    int64_t get_alive_count() const { return static_cast<int64_t>(game_.world().alive_count()); }
    double get_last_tick_ms() const { return last_tick_ms_; }
    void set_reveal_map(bool r) { reveal_ = r; }
    bool get_reveal_map() const { return reveal_; }

    // ---- static map ----
    Dictionary get_map_info() const;
    Ref<ArrayMesh> build_terrain_mesh() const;
    Ref<Image> get_terrain_image() const;   // flat colour per cell (minimap)
    TypedArray<Image> get_splat_images(int64_t px_per_cell) const;  // 2 RGBA8 ground-material weight maps
    Ref<Image> get_road_image(int64_t px_per_cell) const;           // RGBH: road distance, half width, village
    PackedFloat32Array get_bridges() const;  // stride 7: ax, az, bx, bz, half width, deck y, style
    Array get_clutter_chunks(double spacing_m, double chunk_m) const;  // grass tufts as per-chunk MultiMesh buffers
    // stride 12: kind, x, ground_y, z, size_x, height, size_z, rot, style (index into get_map_info().styles),
    //            seed (unique, 24-bit), group (index of the main building), role (0 main, 1 annex, 2 tower)
    PackedFloat32Array get_props() const;
    double height_at(Vector2 p) const;

    // ---- dynamic state for rendering ----
    Ref<Image> get_fog_image() const;
    Ref<Image> get_minimap_image() const;
    PackedFloat32Array build_instance_buffer(int64_t unit_type, double alpha) const;  // MultiMesh 3D transform + colour
    PackedInt64Array get_unit_ids() const;     // visible units, same order as get_unit_data
    PackedFloat32Array get_unit_data(double alpha) const;  // stride 8: x, y, z, heading, integrity_frac, team, type, flags
    PackedVector2Array get_order_points(int64_t id) const;
    PackedFloat32Array take_shot_events();     // stride 8: x0, y0, z0, x1, y1, z1, weapon_class, outcome
    PackedFloat32Array take_death_events();    // stride 6: x, y, z, heading, type, team
    PackedFloat32Array get_capture_points() const;  // stride 6: x, y, z, radius, owner, progress
    Dictionary get_team_info(int64_t team) const;
    Dictionary get_unit_type_info(int64_t unit_type) const;
    int64_t get_unit_type_count() const { return sf::unit_type_count(); }
    int64_t pick_unit(Vector2 p, double radius, int64_t team_filter) const;

    // Keeps a CrowdAnimator in sync with visible infantry (rifle/MG/AT): one keyed instance
    // per unit, clip chosen from sim state, stable per-unit variant, corpses on death.
    // Keeps a CrowdAnimator in sync with every visible unit of ONE unit type (both teams):
    // one keyed instance per unit, clip chosen from sim state, corpses on death.
    void sync_crowd(const Ref<CrowdAnimator>& anim, double alpha, int64_t unit_type, double dt);

    // ---- player commands (team 0) ----
    void cmd_move(const PackedInt64Array& ids, Vector2 p, bool queue) { group_cmd(sf::CommandType::Move, ids, p, queue); }
    void cmd_attack_move(const PackedInt64Array& ids, Vector2 p, bool queue) { group_cmd(sf::CommandType::AttackMove, ids, p, queue); }
    void cmd_patrol(const PackedInt64Array& ids, Vector2 p, bool queue) { group_cmd(sf::CommandType::Patrol, ids, p, queue); }
    void cmd_attack_unit(const PackedInt64Array& ids, int64_t target, bool queue);
    void cmd_stop(const PackedInt64Array& ids) { group_cmd(sf::CommandType::Stop, ids, {}, false); }
    void cmd_hold(const PackedInt64Array& ids) { group_cmd(sf::CommandType::Hold, ids, {}, false); }
    void cmd_produce(int64_t unit_type);
    void cmd_set_stance(const PackedInt64Array& ids, int64_t mode);  // 0 auto, 1 stand, 2 crouch, 3 prone
    void cmd_cancel_produce();
    void cmd_set_rally(Vector2 p);

protected:
    static void _bind_methods();

private:
    void group_cmd(sf::CommandType t, const PackedInt64Array& ids, Vector2 p, bool queue);
    bool visible_to_player(size_t slot) const;
    sf::Vec2 interp_pos(size_t s, double alpha) const;
    float interp_heading(size_t s, double alpha) const;

    sf::Game game_;
    bool started_ = false;
    bool paused_ = false;
    bool reveal_ = false;
    double time_scale_ = 1.0;
    double accumulator_ = 0.0;
    double last_tick_ms_ = 0.0;
};

}  // namespace godot
