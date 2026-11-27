extends Node3D
## Standalone visual test. Open res://scenes/WWIIInfantryDemo_v6.tscn and press F6.
## Keys: F fire, H hit, K kneel, L prone, U stand, R run, C combat run, A raise, X stop, J death.

@onready var soldier = $WWIIInfantryUnit
@onready var camera = $Camera3D

func _ready() -> void:
    camera.look_at(Vector3(0.0, 1.03, 0.0), Vector3.UP)

func _unhandled_key_input(event: InputEvent) -> void:
    if not event.pressed or event.echo:
        return
    match event.keycode:
        KEY_F:
            soldier.fire()
        KEY_H:
            # Demonstrate a nonfatal impact and effect at the chest.
            soldier.take_hit(8.0, soldier.global_position + soldier.global_basis * Vector3(0, 1.35, -0.15))
        KEY_K:
            soldier.hunker_down()
        KEY_L:
            soldier.lie_down()
        KEY_U:
            soldier.stand_up()
        KEY_R:
            soldier.run_to(soldier.global_position + soldier.global_basis * Vector3(0.0, 0.0, -3.0))
        KEY_C:
            soldier.run_to_ready(soldier.global_position + soldier.global_basis * Vector3(0.0, 0.0, -3.0))
        KEY_A:
            soldier.aim_weapon()
        KEY_X:
            soldier.stop_moving()
        KEY_J:
            soldier.die()
