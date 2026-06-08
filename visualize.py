import time
from typing import Any, Dict, List, Union

import imageio.v2 as imageio
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import open3d as o3d
from tqdm import tqdm


def _make_overlay_drawer(font_size: int = 28):
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return lambda frame, lines: frame

    font = None
    for path in ("arial.ttf", "C:/Windows/Fonts/arial.ttf",
                 "C:/Windows/Fonts/consola.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"):
        try:
            font = ImageFont.truetype(path, font_size)
            break
        except (IOError, OSError):
            continue
    if font is None:
        font = ImageFont.load_default()

    pad = 12
    line_h = font_size + 6

    def overlay(frame, lines):
        if not lines:
            return frame
        pil = Image.fromarray(frame).convert('RGBA')
        plate = Image.new('RGBA', pil.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(plate)
        widths = []
        for ln in lines:
            try:
                bbox = d.textbbox((0, 0), ln, font=font)
                widths.append(bbox[2] - bbox[0])
            except AttributeError:
                widths.append(font.getsize(ln)[0])
        w = max(widths) + 2 * pad
        h = line_h * len(lines) + 2 * pad
        d.rectangle((20, 20, 20 + w, 20 + h), fill=(0, 0, 0, 170))
        for i, ln in enumerate(lines):
            d.text((20 + pad, 20 + pad + i * line_h),
                   ln, font=font, fill=(255, 255, 255, 255))
        return np.asarray(Image.alpha_composite(pil, plate).convert('RGB'))

    return overlay


def render_mp4(geometry_snapshots, faces_snapshots, output_mp4, fps=30,
               step_numbers=None, dt=None, pbh_counts=None,
               extra_label=None):
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=1920, height=1080, visible=True)
    mesh_vis = o3d.geometry.TriangleMesh()
    mesh_vis.vertices = o3d.utility.Vector3dVector(geometry_snapshots[0])
    mesh_vis.triangles = o3d.utility.Vector3iVector(faces_snapshots[0].astype(np.int32))
    mesh_vis.compute_vertex_normals()
    vis.add_geometry(mesh_vis)

    opt = vis.get_render_option()
    opt.mesh_show_back_face = True

    overlay = _make_overlay_drawer(font_size=30)

    with imageio.get_writer(
        output_mp4,
        fps=fps,
        codec="libx264",
        ffmpeg_params=["-crf", "20"],
    ) as writer:
        iterator = zip(geometry_snapshots, faces_snapshots)
        for i, (verts, faces) in enumerate(tqdm(iterator,
                                                desc="Rendering",
                                                total=len(geometry_snapshots))):
            mesh_vis.vertices = o3d.utility.Vector3dVector(verts)
            mesh_vis.triangles = o3d.utility.Vector3iVector(faces.astype(np.int32))
            mesh_vis.compute_vertex_normals()
            vis.update_geometry(mesh_vis)
            vis.poll_events()
            vis.update_renderer()
            img = vis.capture_screen_float_buffer(do_render=True)
            frame = (np.asarray(img) * 255.0).astype(np.uint8)

            lines = []
            if step_numbers is not None and i < len(step_numbers):
                s = int(step_numbers[i])
                lines.append(f"step  {s:>7d}")
                if dt is not None:
                    lines.append(f"t     {s * float(dt):.5f}")
            lines.append(f"V     {verts.shape[0]:>6d}")
            lines.append(f"F     {faces.shape[0]:>6d}")
            if pbh_counts is not None and i < len(pbh_counts):
                lines.append(f"PBH   {int(pbh_counts[i]):>6d}")
            if extra_label:
                lines.append(str(extra_label))
            frame = overlay(frame, lines)

            writer.append_data(frame)

    vis.destroy_window()


def visualize_simulation(snapshots_verts, snapshots_faces, fps=30):
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=1920, height=1080, visible=True)

    mesh_vis = o3d.geometry.TriangleMesh()
    mesh_vis.vertices = o3d.utility.Vector3dVector(snapshots_verts[0])
    mesh_vis.triangles = o3d.utility.Vector3iVector(snapshots_faces[0].astype(np.int32))
    mesh_vis.compute_vertex_normals()
    vis.add_geometry(mesh_vis)

    opt = vis.get_render_option()
    opt.mesh_show_back_face = True

    vis.poll_events()
    vis.update_renderer()

    frame_time = 1.0 / fps

    for verts, faces in zip(snapshots_verts, snapshots_faces):
        start = time.time()

        mesh_vis.vertices = o3d.utility.Vector3dVector(verts)
        mesh_vis.triangles = o3d.utility.Vector3iVector(faces.astype(np.int32))
        mesh_vis.compute_vertex_normals()
        vis.update_geometry(mesh_vis)
        vis.poll_events()
        vis.update_renderer()

        elapsed = time.time() - start
        if elapsed < frame_time:
            time.sleep(frame_time - elapsed)

    vis.destroy_window()


def plot_energy_graphs(history_Ek: List[float],
                       history_Ep: List[float],
                       history_Etotal: List[float],
                       history_gamma_max: List[float],
                       dt: float,
                       pbh_event_times: Union[List[float], None] = None,
                       save_path: str = "energy_plots.png",
                       dpi: int = 300):
    t = np.arange(len(history_Ek)) * dt

    with plt.rc_context({
        'axes.titlesize': 12,
        'axes.labelsize': 11,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'axes.grid': True,
        'grid.alpha': 0.35,
        'grid.linestyle': '--',
    }):
        fig, axs = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
        fig.suptitle('Энергетика и кинематика доменной стенки',
                     fontsize=15, fontweight='bold', y=0.995)

        axs[0].plot(t, history_Ek, color='#c33', linewidth=1.5, label=r'$E_k$')
        axs[0].plot(t, history_Ep, color='#26c', linewidth=1.5,
                    label=r'$E_p = \sigma \cdot \mathrm{Area}$')
        axs[0].set_ylabel('Энергия')
        axs[0].set_title('Кинетическая и потенциальная энергии')
        axs[0].legend(loc='upper right')

        axs[1].plot(t, history_Etotal, color='#642f9e', linewidth=1.8)
        axs[1].set_ylabel(r'$E_{\mathrm{total}}$')
        axs[1].set_title('Полная энергия системы (контроль сохранения)')
        if len(history_Etotal) > 1:
            E_arr = np.asarray(history_Etotal, dtype=np.float64)
            E_med = float(np.median(E_arr))
            axs[1].axhline(E_med, color='gray', linewidth=0.8,
                           linestyle=':', alpha=0.7,
                           label=f'медиана $E$ = {E_med:.4g}')
            axs[1].legend(loc='upper right')

        axs[2].plot(t, history_gamma_max, color='#1a7a35', linewidth=1.4)
        axs[2].set_ylabel(r'$\gamma_{\max}$')
        axs[2].set_title(r'Максимальный лоренц-фактор $\gamma_{\max} = \max_i \gamma_i$')
        axs[2].set_yscale('log')
        axs[2].set_xlabel('Время симуляции $t$')

        if pbh_event_times:
            PBH_LINE_COLOR = "#11dae8"
            for ax in axs:
                for t_e in pbh_event_times:
                    ax.axvline(t_e, color=PBH_LINE_COLOR, alpha=0.2,
                               linewidth=1.6, linestyle='--', zorder=2.5)

            top_ax = axs[0]
            y_top_min, y_top_max = top_ax.get_ylim()
            y_marker = y_top_max + 0.05 * (y_top_max - y_top_min)
            top_ax.scatter(
                pbh_event_times,
                np.full(len(pbh_event_times), y_marker),
                marker='v', s=70, color=PBH_LINE_COLOR,
                edgecolors='white', linewidths=0.6,
                zorder=5, clip_on=False,
            )
            top_ax.set_ylim(y_top_min, y_top_max + 0.12 * (y_top_max - y_top_min))

            handles, labels = axs[1].get_legend_handles_labels()
            handles.append(Line2D([0], [0], color=PBH_LINE_COLOR, alpha=0.85,
                                  linewidth=1.8, linestyle='--'))
            labels.append(f'Событие ПЧД ({len(pbh_event_times)})')
            axs[1].legend(handles, labels, loc='upper right')

        plt.tight_layout(rect=(0, 0, 1, 0.985))
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.show()


def plot_pbh_spectrum(records: List[Dict[str, Any]],
                      total_sim_time: float,
                      save_path: str = "pbh_spectrum.png",
                      dpi: int = 300,
                      mass_resolution_cut: float = 1.7e-4) -> None:
    if not records:
        print("ПЧД не обнаружено — спектр построить нечего.")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.text(0.5, 0.5, 'ПЧД не обнаружено',
                ha='center', va='center', fontsize=15, transform=ax.transAxes,
                fontweight='bold')
        ax.set_title('Спектр первичных чёрных дыр', fontsize=14)
        ax.set_axis_off()
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.show()
        return

    masses = np.array([r['mass'] for r in records], dtype=np.float64)
    masses_lab = np.array([r['mass_lab'] for r in records], dtype=np.float64)
    times = np.array([r['t'] for r in records], dtype=np.float64)
    radii = np.array([r['radius_max'] for r in records], dtype=np.float64)
    v_com = np.array([r['v_COM_mag'] for r in records], dtype=np.float64)

    PBH_COLOR = '#1f3b8a'

    t_max = max(total_sim_time, float(times.max()) * 1.05) if len(times) else total_sim_time
    M_min = float(masses.min()) if masses.min() > 0 else 1e-12
    M_max = float(masses.max())
    dirty_mask = masses < mass_resolution_cut
    dirty_mass = float(masses[dirty_mask].sum())
    total_mass = float(masses.sum())
    dirty_mass_frac = 100.0 * dirty_mass / total_mass if total_mass > 0 else 0.0

    style = {
        'axes.titlesize': 12,
        'axes.titleweight': 'bold',
        'axes.labelsize': 11,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 9.5,
        'legend.framealpha': 0.9,
        'axes.grid': True,
        'grid.alpha': 0.35,
        'grid.linestyle': '--',
    }
    with plt.rc_context(style):
        fig, axs = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle(
            f'Спектр первичных чёрных дыр    (N = {len(masses)})',
            fontsize=14, fontweight='bold', y=0.995,
        )

        ax = axs[0]
        n_bins = max(8, min(50, int(np.sqrt(len(masses))) + 4))
        log_m_min = np.log10(max(M_min, 1e-30))
        log_m_max = np.log10(max(M_max, M_min * (1.0 + 1e-12)))
        min_log_span = np.log10(1.4)
        if log_m_max - log_m_min < min_log_span:
            log_mid = 0.5 * (log_m_min + log_m_max)
            half = 0.5 * min_log_span
            log_m_min = log_mid - half
            log_m_max = log_mid + half
        bins = np.logspace(log_m_min, log_m_max, n_bins + 1)
        if mass_resolution_cut > M_min:
            ax.axvspan(
                M_min,
                min(mass_resolution_cut, M_max),
                color='gray',
                alpha=0.18,
                zorder=0,
                label=(
                    rf'$M < {mass_resolution_cut:.0e}$: '
                    rf'$\Sigma M = {dirty_mass:.3g}$ '
                    rf'({dirty_mass_frac:.1f}\%)'
                ),
            )
        ax.axvline(mass_resolution_cut, color='gray', linewidth=1.2,
                   linestyle='--', alpha=0.85, zorder=2)
        ax.hist(masses, bins=bins, color=PBH_COLOR,
                edgecolor='white', linewidth=0.4, alpha=0.92)
        counts_total, _ = np.histogram(masses, bins=bins)
        ax.set_xscale('log')
        c_max = int(counts_total.max()) if counts_total.size else 1
        if c_max >= 30 and (c_max / max(counts_total[counts_total > 0].min(), 1)) > 30:
            ax.set_yscale('log')
        else:
            ax.set_yscale('linear')
            ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=min(10, c_max + 1)))
            ax.set_ylim(0, c_max + max(1, int(0.15 * c_max)))
        ax.set_xlabel(r'Масса ПЧД, $E_{\mathrm{lab}}$')
        ax.set_ylabel(r'Число ПЧД на бин')
        ax.set_title('(a) Дифференциальный спектр масс')
        ax.legend(loc='upper right')
        stats_txt = (
            f'$N_{{\\mathrm{{PBH}}}}$ = {len(masses)}\\n'
            f'$\\Sigma M_{{\\mathrm{{PBH}}}}$ = {masses.sum():.3g}'
        )
        ax.text(0.02, 0.97, stats_txt, transform=ax.transAxes,
                fontsize=9, va='top', ha='left',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                          edgecolor='lightgray', alpha=0.92))

        ax = axs[1]
        ax.scatter(times, masses,
                   s=44, alpha=0.85, c=PBH_COLOR, marker='o',
                   edgecolors='white', linewidths=0.5)
        ax.set_yscale('log')
        ax.set_xlabel(r'Момент образования $t$')
        ax.set_ylabel(r'Масса $E_{\mathrm{lab}}$')
        ax.set_xlim(0, t_max)
        ax.axhline(mass_resolution_cut, color='gray', linewidth=1.2,
                   linestyle='--', alpha=0.85, zorder=1.5)
        if mass_resolution_cut > M_min:
            ax.axhspan(M_min, min(mass_resolution_cut, M_max),
                       color='gray', alpha=0.12, zorder=0)
        ax.set_title('(b) Образование ПЧД во времени')

        plt.tight_layout(rect=(0, 0, 1, 0.94))
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.show()
