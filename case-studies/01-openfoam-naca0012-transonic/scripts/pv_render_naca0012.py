#!/usr/bin/env python3
"""Headless ParaView (pvbatch --mesa) renderer for OpenFOAM NACA 0012 transonic flow.

Usage:
    pvbatch --mesa --backend llvmpipe --force-offscreen-rendering --disable-xdisplay-test \
        scripts/pv_render_naca0012.py <case_dir> <out_png> [aoa_deg] [mach_inf]
"""

import os
import sys
from paraview.simple import *

paraview.simple._DisableFirstRenderCameraReset()


def setup_2d_camera(view, cx=0.55, cy=-0.05, cz=0.05, scale=0.62):
    view.InteractionMode = "2D"
    view.CameraPosition = [cx, cy - 5.0, cz]
    view.CameraFocalPoint = [cx, cy, cz]
    view.CameraViewUp = [0.0, 0.0, 1.0]
    view.CameraParallelProjection = 1
    view.CameraParallelScale = scale
    view.UseColorPaletteForBackground = 0
    view.Background = [0.08, 0.10, 0.14]
    view.OrientationAxesVisibility = 0


def configure_scalar_bar(lut, view, title, pos):
    bar = GetScalarBar(lut, view)
    bar.Title = title
    bar.ComponentTitle = ""
    bar.Orientation = "Horizontal"
    bar.WindowLocation = "Any Location"
    bar.Position = pos
    bar.ScalarBarLength = 0.38
    bar.ScalarBarThickness = 14
    bar.TitleFontSize = 18
    bar.LabelFontSize = 15
    bar.TitleColor = [1.0, 1.0, 1.0]
    bar.LabelColor = [1.0, 1.0, 1.0]
    bar.Visibility = 1
    return bar


def main():
    if len(sys.argv) < 3:
        print("Usage: pv_render_naca0012.py <case_dir> <out_png> [aoa_deg] [mach_inf]")
        sys.exit(1)

    case_dir = os.path.abspath(sys.argv[1])
    out_png = os.path.abspath(sys.argv[2])
    aoa_deg = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
    mach_inf = float(sys.argv[4]) if len(sys.argv) > 4 else 0.75

    foam_file = os.path.join(case_dir, "case.foam")
    if not os.path.exists(foam_file):
        with open(foam_file, "w"):
            pass

    reader = OpenFOAMReader(registrationName="case.foam", FileName=foam_file)
    reader.CaseType = "Reconstructed Case"
    reader.SkipZeroTime = 1
    reader.UpdatePipelineInformation()

    timesteps = list(reader.TimestepValues)
    latest_t = timesteps[-1] if timesteps else 0.0
    print(f"Rendering {foam_file} at Time={latest_t}, available timesteps={timesteps}")

    reader.MeshRegions = ["internalMesh"]
    reader.CellArrays = ["Ma", "p", "U", "T"]
    reader.UpdatePipeline(time=latest_t)

    # Convert cell data to point data for smooth contour & streamline evaluation
    c2p = CellDatatoPointData(registrationName="CellToPoint", Input=reader)
    c2p.UpdatePipeline(time=latest_t)

    # Slice at mid-span y = -0.05
    slc = Slice(registrationName="MidSpanSlice", Input=c2p)
    slc.SliceType = "Plane"
    slc.SliceType.Origin = [0.0, -0.05, 0.0]
    slc.SliceType.Normal = [0.0, 1.0, 0.0]
    slc.UpdatePipeline(time=latest_t)

    # Compute dimensionless static pressure p / p_inf
    calc = Calculator(registrationName="PressureRatio", Input=slc)
    calc.ResultArrayName = "p_ratio"
    calc.Function = "p / 100000.0"
    calc.UpdatePipeline(time=latest_t)

    # Sonic contour line Ma = 1.0
    sonic = Contour(registrationName="SonicLine", Input=calc)
    sonic.ContourBy = ["POINTS", "Ma"]
    sonic.Isosurfaces = [1.0]
    sonic.UpdatePipeline(time=latest_t)

    # Streamlines seeded upstream of leading edge
    streams = StreamTracer(registrationName="Streamlines", Input=calc, SeedType="Line")
    streams.Vectors = ["POINTS", "U"]
    streams.MaximumStreamlineLength = 4.5
    streams.SeedType.Point1 = [-0.7, -0.05, -0.55]
    streams.SeedType.Point2 = [-0.7, -0.05, 0.65]
    streams.SeedType.Resolution = 34
    streams.UpdatePipeline(time=latest_t)

    # Layout with 2 stacked views: Top = Mach + Sonic Line + Streamlines; Bottom = p / p_inf
    layout = CreateLayout(name="NACA0012Layout")
    view_top = CreateRenderView()
    view_bot = CreateRenderView()
    layout.SplitVertical(0, 0.5)
    layout.AssignView(1, view_top)
    layout.AssignView(2, view_bot)
    layout.SetSize(1800, 1500)

    # --- Top View: Mach Number + Sonic Line + Streamlines ---
    SetActiveView(view_top)
    setup_2d_camera(view_top, cx=0.52, cy=-0.05, cz=0.04, scale=0.56)

    disp_ma = Show(calc, view_top)
    ColorBy(disp_ma, ("POINTS", "Ma"))
    ma_lut = GetColorTransferFunction("Ma")
    ma_lut.ApplyPreset("Turbo", True)
    ma_range = calc.PointData.GetArray("Ma").GetRange()
    ma_max = min(1.45, max(1.05, ma_range[1]))
    ma_lut.RescaleTransferFunction(0.0, ma_max)
    configure_scalar_bar(ma_lut, view_top, "Mach Number (Ma)", [0.58, 0.06])

    disp_sonic = Show(sonic, view_top)
    disp_sonic.Representation = "Wireframe"
    ColorBy(disp_sonic, None)
    disp_sonic.AmbientColor = [1.0, 1.0, 1.0]
    disp_sonic.DiffuseColor = [1.0, 1.0, 1.0]
    disp_sonic.LineWidth = 3.0

    disp_stream = Show(streams, view_top)
    disp_stream.Representation = "Wireframe"
    ColorBy(disp_stream, None)
    disp_stream.AmbientColor = [0.92, 0.96, 1.0]
    disp_stream.DiffuseColor = [0.92, 0.96, 1.0]
    disp_stream.Opacity = 0.72
    disp_stream.LineWidth = 1.4

    txt_top = Text(registrationName="TitleTop")
    txt_top.Text = f"NACA 0012 Transonic Flow (M_inf={mach_inf:.2f}, AoA={aoa_deg:.1f} deg, Iter={int(latest_t)}) | Mach Contours, M=1.0 Sonic Line & Streamlines"
    disp_txt_top = Show(txt_top, view_top)
    disp_txt_top.WindowLocation = "Upper Left Corner"
    disp_txt_top.FontSize = 18
    disp_txt_top.Bold = 1
    disp_txt_top.Color = [1.0, 1.0, 1.0]

    # --- Bottom View: Pressure Ratio (p / p_inf) ---
    SetActiveView(view_bot)
    setup_2d_camera(view_bot, cx=0.52, cy=-0.05, cz=0.04, scale=0.56)

    disp_p = Show(calc, view_bot)
    ColorBy(disp_p, ("POINTS", "p_ratio"))
    p_lut = GetColorTransferFunction("p_ratio")
    p_lut.ApplyPreset("Cool to Warm (Extended)", True)
    p_range = calc.PointData.GetArray("p_ratio").GetRange()
    p_lo = max(0.55, p_range[0]) if p_range[0] < 0.45 else p_range[0]
    p_hi = min(1.45, p_range[1]) if p_range[1] > 1.60 else p_range[1]
    p_lut.RescaleTransferFunction(p_lo, p_hi)
    configure_scalar_bar(p_lut, view_bot, "Static Pressure Ratio (p / p_inf)", [0.58, 0.06])

    p_iso = Contour(registrationName="PressureContours", Input=calc)
    p_iso.ContourBy = ["POINTS", "p_ratio"]
    n_iso = 14
    p_iso.Isosurfaces = [p_lo + (p_hi - p_lo) * (i + 1) / (n_iso + 1) for i in range(n_iso)]
    p_iso.UpdatePipeline(time=latest_t)
    disp_piso = Show(p_iso, view_bot)
    disp_piso.Representation = "Wireframe"
    ColorBy(disp_piso, None)
    disp_piso.AmbientColor = [0.15, 0.15, 0.15]
    disp_piso.DiffuseColor = [0.15, 0.15, 0.15]
    disp_piso.LineWidth = 1.1
    disp_piso.Opacity = 0.65

    txt_bot = Text(registrationName="TitleBot")
    txt_bot.Text = f"Static Pressure Field (p / p_inf) | Range: [{p_range[0]:.3f}, {p_range[1]:.3f}] | Ma_max = {ma_range[1]:.3f}"
    disp_txt_bot = Show(txt_bot, view_bot)
    disp_txt_bot.WindowLocation = "Upper Left Corner"
    disp_txt_bot.FontSize = 18
    disp_txt_bot.Bold = 1
    disp_txt_bot.Color = [1.0, 1.0, 1.0]

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    SaveScreenshot(out_png, layout, ImageResolution=[1800, 1500])
    print(f"Saved ParaView visualization: {out_png}")


if __name__ == "__main__":
    main()
