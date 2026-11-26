"""Four camera operator display. Import only after Kit has started."""

import asyncio

import omni.kit.app
import omni.ui as ui
import omni.usd
from omni.kit.widget.viewport import ViewportWidget
from pxr import UsdGeom

from scene import CAMERA_SUFFIX, ROBOT_PATH


class TeleopView:
    """Own the viewport widgets and hide editor panels for this process only."""

    def __init__(self):
        stage = omni.usd.get_context().get_stage()
        wrist = ROBOT_PATH + CAMERA_SUFFIX
        if not stage.GetPrimAtPath(wrist).IsA(UsdGeom.Camera):
            raise RuntimeError(f"Robot camera not found: {wrist}")
        cameras = [(name, f"/OmxTeleopViews/{name}") for name in ("Top", "Front", "Overview")]
        cameras.append(("Robot Camera", wrist))
        self.widgets = []
        self.window = ui.Window("OMX Teleoperation", width=1280, height=800)
        with self.window.frame:
            with ui.VStack(spacing=4):
                for row in (cameras[:2], cameras[2:]):
                    with ui.HStack(spacing=4):
                        for title, camera_path in row:
                            with ui.VStack(spacing=2):
                                ui.Label(title, height=24, alignment=ui.Alignment.CENTER)
                                # A fixed display texture bounds the cost of four RTX views.
                                # This does not change the dataset camera's resolution.
                                self.widgets.append(ViewportWidget(
                                    camera_path=camera_path, resolution=(640, 480)))
        self.task = asyncio.ensure_future(self._arrange())

    async def _arrange(self):
        app = omni.kit.app.get_app()
        for _ in range(3):
            await app.next_update_async()
        anchor = ui.Workspace.get_window("Viewport")
        if anchor:
            self.window.dock_in(anchor, ui.DockPosition.SAME)
        # Allow delayed startup panels to appear before hiding them as well.
        for _ in range(10):
            for window in ui.Workspace.get_windows():
                if window.title != self.window.title and window.visible:
                    window.visible = False
            self.window.visible = True
            await app.next_update_async()
        print("[OMX] Four views ready: Top | Front / Overview | Robot Camera", flush=True)

    def close(self):
        self.task.cancel()
        for widget in self.widgets:
            widget.destroy()
        self.window.destroy()
