def capture_behavior(data):
    mouse_path = data.get("mouse_path", [])
    click_times = data.get("click_times", [])

    return {
        "mouse_path": mouse_path,
        "click_times": click_times
    }
