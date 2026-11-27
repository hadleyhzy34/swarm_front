extends CharacterBody3D
## Rig-v6: corrected forward run; separate low-ready rifle run with two hand contacts.
## All clips are in-place; game code supplies hit points and calls take_hit().

enum Stance { STAND, HUNKER, PRONE }

@export var walk_speed: float = 2.1
@export var run_speed: float = 4.6
@export var combat_run_speed: float = 3.9
@export var acceleration: float = 12.0
@export var turn_speed: float = 7.0
@export var arrival_radius: float = 0.15

var _stance: Stance = Stance.STAND
var _requested_stance: Stance = Stance.STAND
var _weapon_ready := false
var _dead := false
var _pending_fire := false
var _moving := false
var _running := false
var _combat_running := false
var _ready_requested := false
var _target := Vector3.ZERO
var _busy: String = ""
var _playing: String = ""
var _anim: AnimationPlayer
var _collider: CollisionShape3D
var _skeleton: Skeleton3D
var _muzzle_socket: BoneAttachment3D
var _smoke: GPUParticles3D
var _flash: GPUParticles3D
var _shot_marker: float = -1.0
var health: float = 100.0

@export var max_health: float = 100.0
@export var enable_smoke: bool = true
@export var enable_flash: bool = true
@export var enable_blood_mist: bool = false
@export var hit_particle_count: int = 12

const MUZZLE_BONE_OFFSET := Vector3(0.178, 0.411, -0.018)
const BARREL_AXIS_LOCAL := Vector3(0.356, 0.933, 0.0)
const SHOT_FRACTION := {"fire": 0.745, "fire_ready": 0.38,
    "fire_hunkered": 0.37, "fire_prone": 0.36}
const SMOKE_TEXTURE := preload("res://effects/muzzle_smoke.png")
const HIT_TEXTURE := preload("res://effects/impact_dust.png")


func _ready() -> void:
    _anim = find_child("AnimationPlayer", true, false) as AnimationPlayer
    _collider = get_node_or_null("CollisionShape3D") as CollisionShape3D
    if _collider != null and _collider.shape != null:
        _collider.shape = _collider.shape.duplicate()
    if _anim != null:
        _anim.animation_finished.connect(_on_animation_finished)
    health = max_health
    _ensure_looping_clips()
    _setup_muzzle_effects()
    _change_collision_shape(Stance.STAND)
    _update_idle()

func move_to(destination: Vector3) -> void:
    _target = destination
    _moving = true
    _running = false
    _combat_running = false
    _requested_stance = Stance.STAND
    _advance_actions()

func run_to(destination: Vector3) -> void:
    _target = destination
    _moving = true
    _running = true
    _combat_running = false
    _requested_stance = Stance.STAND
    _advance_actions()

## Raise the Kar98k without shooting, then use the low-ready rifle run.
func run_to_ready(destination: Vector3) -> void:
    if _dead:
        return
    _target = destination
    _moving = true
    _running = true
    _combat_running = true
    _ready_requested = true
    _requested_stance = Stance.STAND
    _advance_actions()

func aim_weapon() -> void:
    if _dead:
        return
    _ready_requested = true
    _advance_actions()

func stop_moving() -> void:
    _moving = false
    _running = false
    _combat_running = false
    if not _dead and _busy == "":
        _update_idle()

func fire() -> void:
    if _dead:
        return
    _pending_fire = true
    _advance_actions()

func lie_down() -> void:
    if _dead:
        return
    _moving = false
    _combat_running = false
    _requested_stance = Stance.PRONE
    _advance_actions()

func hunker_down() -> void:
    if _dead:
        return
    _moving = false
    _combat_running = false
    _requested_stance = Stance.HUNKER
    _advance_actions()

func stand_up() -> void:
    if _dead:
        return
    _requested_stance = Stance.STAND
    _advance_actions()

## Call this from a projectile collision / hitscan result, with an actual world-space contact position.
## A nonfatal hit plays the right pose-specific hit reaction and creates dust / optional blood mist.
func take_hit(damage: float = 20.0, hit_world_position: Vector3 = Vector3.ZERO) -> void:
    if _dead:
        return
    var contact: Vector3 = hit_world_position
    if contact == Vector3.ZERO:
        contact = global_position + global_basis * Vector3(0.0, 1.32, -0.135)
    _spawn_impact_fx(contact)
    health = maxf(0.0, health - maxf(0.0, damage))
    if health <= 0.0:
        die()
        return
    _pending_fire = false
    _shot_marker = -1.0
    if _anim != null:
        _anim.stop()
    # These clips are authored to start/end in the matching stance.
    match _stance:
        Stance.PRONE:
            _play_once("hit_react_prone", 0.06)
        Stance.HUNKER:
            _play_once("hit_react_hunkered", 0.06)
        Stance.STAND:
            _play_once("hit_react_armed" if _weapon_ready else "hit_react", 0.06)

func die() -> void:
    if _dead:
        return
    _dead = true
    _moving = false
    _combat_running = false
    _pending_fire = false
    _shot_marker = -1.0
    velocity = Vector3.ZERO
    # Death clips are authored from an upright pose; exit low stances first in
    # gameplay if you require a separate prone/hunkered ragdoll death.
    _play_once("death_armed" if _weapon_ready else "death", 0.12)

func _physics_process(delta: float) -> void:
    if _dead:
        return
    if _shot_marker >= 0.0 and _anim != null and _anim.is_playing():
        if _anim.current_animation_position >= _shot_marker:
            _shot_marker = -1.0
            _emit_muzzle_effects()
    var desired_velocity := Vector3.ZERO
    if _moving and _stance == Stance.STAND and _busy == "" and (not _weapon_ready or _combat_running):
        var to_target := _target - global_position
        to_target.y = 0.0
        if to_target.length() <= arrival_radius:
            _moving = false
        else:
            var direction := to_target.normalized()
            desired_velocity = direction * (combat_run_speed if _combat_running and _weapon_ready else (run_speed if _running else walk_speed))
            var facing_angle := atan2(-direction.x, -direction.z)
            rotation.y = lerp_angle(rotation.y, facing_angle, clampf(turn_speed * delta, 0.0, 1.0))

    velocity.x = move_toward(velocity.x, desired_velocity.x, acceleration * delta)
    velocity.z = move_toward(velocity.z, desired_velocity.z, acceleration * delta)
    if not is_on_floor():
        velocity += get_gravity() * delta
    elif velocity.y < 0.0:
        velocity.y = 0.0
    move_and_slide()

    if _busy == "":
        _advance_actions()
        if _busy == "":
            if _moving and _stance == Stance.STAND and (not _weapon_ready or _combat_running):
                _play_loop("run_rifle_ready_loop" if _combat_running and _weapon_ready else ("run_loop" if _running else "move_loop"))
            else:
                _update_idle()

func _advance_actions() -> void:
    if _dead or _busy != "":
        return
    if _requested_stance != _stance:
        if _stance != Stance.STAND:
            _play_once("rise_from_prone" if _stance == Stance.PRONE else "rise_from_hunkered")
        elif _weapon_ready:
            _play_once("stow_weapon")
        elif _requested_stance == Stance.PRONE:
            _play_once("lie_down")
        else:
            _play_once("hunker_down")
        return
    if _pending_fire:
        _pending_fire = false
        match _stance:
            Stance.PRONE: _play_once("fire_prone", 0.08)
            Stance.HUNKER: _play_once("fire_hunkered", 0.08)
            Stance.STAND:
                _play_once("fire_ready" if _weapon_ready else "fire", 0.10)
        return
    if _stance == Stance.STAND and _ready_requested and not _weapon_ready:
        _play_once("raise_weapon")
        return
    if _stance == Stance.STAND and _moving and _combat_running and not _weapon_ready:
        _play_once("raise_weapon")
        return
    if _stance == Stance.STAND and _moving and _weapon_ready and not _combat_running:
        _play_once("stow_weapon")
        return
    _update_idle()

func _update_idle() -> void:
    if _dead or _busy != "":
        return
    match _stance:
        Stance.PRONE: _play_loop("prone_idle_loop")
        Stance.HUNKER: _play_loop("hunkered_idle_loop")
        Stance.STAND:
            _play_loop("aim_idle_loop" if _weapon_ready else "idle_loop")

func _ensure_looping_clips() -> void:
    # Godot may normalize *_loop clip names while importing a glTF animation.
    # Explicitly mark these as cycling so moving doesn't freeze after 1 stride.
    if _anim == null:
        return
    for action in ["idle_loop", "move_loop", "run_loop", "run_rifle_ready_loop", "aim_idle_loop", "prone_idle_loop", "hunkered_idle_loop"]:
        var key := _clip_for(action)
        if key == &"":
            continue
        var anim := _anim.get_animation(key)
        if anim != null:
            anim.loop_mode = Animation.LOOP_LINEAR

func _clip_for(name: String) -> StringName:
    if _anim == null:
        return &""
    for clip in _anim.get_animation_list():
        var part := String(clip).get_file()
        var short_name := part.get_slice(":", part.get_slice_count(":") - 1)
        if short_name == name:
            return clip
        # Some Godot glTF imports strip '_loop' from the displayed name.
        if name.ends_with("_loop") and short_name == name.trim_suffix("_loop"):
            return clip
    return &""

func _play_once(name: String, blend: float = 0.15) -> void:
    var key := _clip_for(name)
    if key == &"":
        push_warning("Missing infantry animation: " + name)
        return
    if _anim == null:
        return
    _busy = name
    _playing = name
    _shot_marker = -1.0
    _anim.play(key, blend)
    if SHOT_FRACTION.has(name):
        var clip := _anim.get_animation(key)
        if clip != null:
            _shot_marker = clip.length * float(SHOT_FRACTION[name])

func _play_loop(name: String) -> void:
    if _anim == null:
        return
    if _playing == name and _anim.is_playing():
        return
    var key := _clip_for(name)
    if key == &"":
        push_warning("Missing infantry loop: " + name)
        return
    _playing = name
    _anim.play(key, 0.16)

func _on_animation_finished(key: StringName) -> void:
    if _busy == "" or key != _clip_for(_busy):
        return
    var completed := _busy
    _busy = ""
    _playing = ""
    match completed:
        "fire", "fire_ready", "raise_weapon":
            _weapon_ready = true
            _ready_requested = false
        "stow_weapon":
            _weapon_ready = false
            _ready_requested = false
        "lie_down":
            _stance = Stance.PRONE
            _weapon_ready = true
            _change_collision_shape(_stance)
        "hunker_down":
            _stance = Stance.HUNKER
            _weapon_ready = true
            _change_collision_shape(_stance)
        "rise_from_prone", "rise_from_hunkered":
            _stance = Stance.STAND
            _weapon_ready = false
            _change_collision_shape(_stance)
        "death", "death_armed":
            if _collider != null:
                _collider.set_deferred("disabled", true)
            return
    _advance_actions()

func _change_collision_shape(stance: Stance) -> void:
    if _collider == null:
        return
    var capsule := _collider.shape as CapsuleShape3D
    if capsule == null:
        return
    match stance:
        Stance.STAND:
            capsule.radius = 0.26
            capsule.height = 1.77
            _collider.position = Vector3(0, 0.89, 0)
            _collider.rotation_degrees = Vector3.ZERO
        Stance.HUNKER:
            # One-knee kneeling has a taller head posture than the old squat.
            capsule.radius = 0.30
            capsule.height = 1.52
            _collider.position = Vector3(0, 0.76, -0.04)
            _collider.rotation_degrees = Vector3.ZERO
        Stance.PRONE:
            capsule.radius = 0.26
            capsule.height = 1.74
            _collider.position = Vector3(0, 0.27, 0.08)
            _collider.rotation_degrees = Vector3(90, 0, 0)


## Particles are Godot runtime effects, not embedded in glTF.
## BoneAttachment3D follows the rigid Weapon bone, so smoke stays on the actual muzzle.
func _setup_muzzle_effects() -> void:
    var candidates := find_children("*", "Skeleton3D", true, false)
    if candidates.is_empty():
        push_warning("No Skeleton3D found: muzzle particles disabled")
        return
    _skeleton = candidates[0] as Skeleton3D
    if _skeleton == null or _skeleton.find_bone("Weapon") < 0:
        push_warning("Weapon bone missing: muzzle particles disabled")
        return
    _muzzle_socket = BoneAttachment3D.new()
    _muzzle_socket.name = "Kar98kMuzzleSocket"
    _muzzle_socket.bone_name = "Weapon"
    _skeleton.add_child(_muzzle_socket)
    # BoneAttachment3D itself is overwritten by the skeleton every frame.
    # Apply offsets on a child transform instead, so the socket stays at the muzzle.
    var muzzle_offset := Node3D.new()
    muzzle_offset.name = "MuzzleTipOffset"
    _muzzle_socket.add_child(muzzle_offset)
    muzzle_offset.position = MUZZLE_BONE_OFFSET
    muzzle_offset.basis = Basis.looking_at(BARREL_AXIS_LOCAL.normalized(), Vector3(0.0, 0.0, 1.0))
    _smoke = _create_emitter(SMOKE_TEXTURE, Vector2(0.29, 0.29), 18, 0.84,
        0.32, 0.95, 38.0, 0.4, Color(0.83, 0.85, 0.82, 0.50))
    _smoke.name = "MuzzleSmoke"
    muzzle_offset.add_child(_smoke)
    _flash = _create_emitter(HIT_TEXTURE, Vector2(0.095, 0.095), 2, 0.075,
        0.05, 0.12, 18.0, 0.1, Color(1.0, 0.76, 0.39, 0.9))
    _flash.name = "MuzzleFlash"
    muzzle_offset.add_child(_flash)

func _create_emitter(tex: Texture2D, sprite_size: Vector2, count: int, seconds: float,
        vmin: float, vmax: float, deviation: float, updrift: float, tint: Color) -> GPUParticles3D:
    var part := GPUParticles3D.new()
    part.emitting = false
    part.one_shot = true
    part.amount = maxi(count, 1)
    part.lifetime = seconds
    part.explosiveness = 1.0
    part.randomness = 0.5
    part.local_coords = false
    part.transform_align = GPUParticles3D.TRANSFORM_ALIGN_Z_BILLBOARD
    part.visibility_aabb = AABB(Vector3(-2,-2,-2), Vector3(4,4,4))
    var surface := StandardMaterial3D.new()
    surface.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
    surface.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
    surface.cull_mode = BaseMaterial3D.CULL_DISABLED
    surface.vertex_color_use_as_albedo = true
    surface.albedo_texture = tex
    surface.albedo_color = Color.WHITE
    var mesh := QuadMesh.new()
    mesh.size = sprite_size
    mesh.material = surface
    part.draw_pass_1 = mesh
    var process := ParticleProcessMaterial.new()
    process.direction = Vector3(0.0, 0.0, -1.0)
    process.spread = deviation
    process.initial_velocity_min = vmin
    process.initial_velocity_max = vmax
    process.gravity = Vector3(0.0, updrift, 0.0)
    process.damping_min = 0.35
    process.damping_max = 1.1
    process.scale_min = 0.65
    process.scale_max = 1.45
    var fade := Gradient.new()
    fade.set_color(0, Color(tint.r, tint.g, tint.b, 0.0))
    fade.add_point(0.12, tint)
    fade.add_point(0.50, Color(tint.r, tint.g, tint.b, tint.a * 0.55))
    fade.set_color(fade.get_point_count() - 1, Color(tint.r, tint.g, tint.b, 0.0))
    var gradient_tex := GradientTexture1D.new()
    gradient_tex.gradient = fade
    process.color_ramp = gradient_tex
    part.process_material = process
    return part

func _emit_muzzle_effects() -> void:
    if _smoke != null and enable_smoke:
        _smoke.restart()
    if _flash != null and enable_flash:
        _flash.restart()

func _spawn_impact_fx(world_point: Vector3) -> void:
    var tint := Color(0.76, 0.71, 0.64, 0.62) # fabric impact dust by default
    if enable_blood_mist:
        tint = Color(0.63, 0.08, 0.07, 0.70)
    var puff := _create_emitter(HIT_TEXTURE, Vector2(0.16, 0.16),
        hit_particle_count, 0.48, 0.1, 0.8, 94.0, -0.8, tint)
    puff.name = "BulletImpactDust"
    var parent_node: Node = get_tree().current_scene
    if parent_node == null:
        parent_node = get_tree().root
    parent_node.add_child(puff)
    puff.global_position = world_point
    puff.restart()
    get_tree().create_timer(1.2).timeout.connect(puff.queue_free)
