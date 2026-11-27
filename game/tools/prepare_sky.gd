extends SceneTree
## Removes the sun from an HDRI so it can light the scene as sky only, and reports where the sun was.
## The DirectionalLight3D in main.gd is the sun; leaving the disk in the HDRI double-counts it in
## the ambient light and washes out every cast shadow.
## Run through tools/build_environment_textures.sh:
##   godot --headless --path game --script res://tools/prepare_sky.gd -- <in.hdr> <clamp>

const OUT := "res://assets/environment/sky.exr"


func _init() -> void:
	var args := OS.get_cmdline_user_args()
	var img := Image.load_from_file(String(args[0]))
	var limit := float(args[1]) if args.size() > 1 else 4.0
	img.convert(Image.FORMAT_RGBH)
	var best := 0.0
	var sun := Vector2i.ZERO
	for y in img.get_height():
		for x in img.get_width():
			var c := img.get_pixel(x, y)
			var m := maxf(c.r, maxf(c.g, c.b))
			if m > best:
				best = m
				sun = Vector2i(x, y)
			if m > limit:
				img.set_pixel(x, y, Color(c.r, c.g, c.b) * (limit / m))
	var u := (float(sun.x) + 0.5) / img.get_width()
	var v := (float(sun.y) + 0.5) / img.get_height()
	# Godot panorama mapping: u = atan2(dir.x, -dir.z) / 2π, v = acos(dir.y) / π.
	var elevation := 90.0 - v * 180.0
	var azimuth := u * 360.0
	var yaw := rad_to_deg(atan2(sin(deg_to_rad(azimuth)), -cos(deg_to_rad(azimuth))))
	print("sun at pixel %s (peak %.0f): elevation %.1f°, panorama azimuth %.1f°" % [sun, best, elevation, azimuth])
	print("  -> DirectionalLight3D.rotation_degrees = Vector3(%.1f, %.1f, 0)" % [-elevation, yaw])
	var path := ProjectSettings.globalize_path(OUT)
	DirAccess.make_dir_recursive_absolute(path.get_base_dir())
	img.save_exr(path)
	print("wrote ", path)
	quit(0)
