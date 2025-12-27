"""
DSP Project - Task 5: Real-Time DSP Simulation (OPTIMIZED ANIMATED VERSION)
Fast animation with dspcat.jpg
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy import signal
from PIL import Image
import time

print("="*60)
print("DSP PROJECT - TASK 5: REAL-TIME FILTERING DEMO")
print("="*60)

print("\n✓ Loading dspcat.jpg...")

try:
    img = Image.open("dspcat.jpg").convert('L')
    img = np.array(img, dtype=np.float64)
    
    if max(img.shape) > 128:
        img_pil = Image.fromarray(img.astype(np.uint8))
        img_pil = img_pil.resize((128, 128), Image.Resampling.LANCZOS)
        img = np.array(img_pil, dtype=np.float64)
    
    original = img
    print(f"✓ Image loaded: {img.shape}")
except:
    print("ERROR: dspcat.jpg not found!")
    print("Please ensure dspcat.jpg is in the same folder.")
    exit()

noisy = original + np.random.randn(*original.shape) * 25
noisy = np.clip(noisy, 0, 255)


FILTER = 'smooth'  

print(f"✓ Selected filter: {FILTER.upper()}")

# ========== ROW-BY-ROW PROCESSING ==========
print("✓ Processing image row-by-row...")

def filter_row_context(img, row_idx, filter_type):
    """Process single row with context from neighbors"""
    rows = img.shape[0]

    start = max(0, row_idx - 1)
    end = min(rows, row_idx + 2)
    context = img[start:end,]
    
    if filter_type == 'smooth':
        kernel = np.ones((3, 3)) / 9
        result = signal.convolve2d(context, kernel, mode='same', boundary='symm')
        return result[min(1, row_idx), :] 
    
    elif filter_type == 'edge':
        kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        ky = kx.T
        gx = signal.convolve2d(context, kx, mode='same', boundary='symm')
        gy = signal.convolve2d(context, ky, mode='same', boundary='symm')
        result = np.sqrt(gx**2 + gy**2)
        return result[min(1, row_idx), :]
    
    elif filter_type == 'sharpen':
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        result = signal.convolve2d(context, kernel, mode='same', boundary='symm')
        return result[min(1, row_idx),]
    
    return img[row_idx, :]

output = np.zeros_like(noisy)
processing_times = []

for i in range(noisy.shape[0]):
    start_time = time.time()
    output[i, :] = filter_row_context(noisy, i, FILTER)
    output[i, :] = np.clip(output[i, :], 0, 255)
    elapsed = (time.time() - start_time) * 1000
    processing_times.append(elapsed)

print(f"✓ Processing complete")
print(f"  Avg time: {np.mean(processing_times):.3f} ms/row")

print("\n✓ Creating animation...")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.patch.set_facecolor('white')
fig.suptitle(f'Real-Time DSP: {FILTER.upper()} Filter', 
             fontsize=14, fontweight='bold')

im1 = axes[0].imshow(np.zeros_like(noisy), cmap='gray', vmin=0, vmax=255)
axes[0].set_title('Input (Noisy)', fontsize=11)
axes[0].axis('off')
line1 = axes[0].axhline(y=0, color='red', linewidth=2, alpha=0.8)

im2 = axes[1].imshow(np.zeros_like(output), cmap='gray', vmin=0, vmax=255)
axes[1].set_title(f'Output ({FILTER.upper()})', fontsize=11)
axes[1].axis('off')
line2 = axes[1].axhline(y=0, color='red', linewidth=2, alpha=0.8)

axes[2].set_title('Processing Time', fontsize=11)
axes[2].set_xlabel('Row', fontsize=9)
axes[2].set_ylabel('Time (ms)', fontsize=9)
axes[2].grid(True, alpha=0.3)
axes[2].set_xlim([0, noisy.shape[0]])
axes[2].set_ylim([0, max(processing_times) * 1.2])

time_line, = axes[2].plot([], [], 'b-', linewidth=1.5)
avg_line = axes[2].axhline(y=0, color='r', linestyle='--', linewidth=2, alpha=0)

def init():
    im1.set_data(np.zeros_like(noisy))
    im2.set_data(np.zeros_like(output))
    time_line.set_data([], [])
    return [im1, im2, line1, line2, time_line, avg_line]

def animate(frame):
    display_input = np.zeros_like(noisy)
    display_output = np.zeros_like(output)
    
    display_input[:frame+1, :] = noisy[:frame+1, :]
    display_output[:frame+1, :] = output[:frame+1, :]
    
    im1.set_data(display_input)
    im2.set_data(display_output)
    
    line1.set_ydata([frame, frame])
    line2.set_ydata([frame, frame])
 
    if frame > 0:
        x = list(range(frame + 1))
        y = processing_times[:frame + 1]
        time_line.set_data(x, y)
        
        avg = np.mean(processing_times[:frame + 1])
        avg_line.set_ydata([avg, avg])
        avg_line.set_alpha(0.7)
        avg_line.set_label(f'Avg: {avg:.2f}ms')
        axes[2].legend(fontsize=8, loc='upper right')
    
    return [im1, im2, line1, line2, time_line, avg_line]

frames = list(range(0, noisy.shape[0], 2))
anim = FuncAnimation(fig, animate, init_func=init, frames=frames,
                    interval=50, blit=True, repeat=True)

plt.tight_layout()

print("✓ Saving animation (15-20 seconds)...")
writer = PillowWriter(fps=20)
anim.save('task5_realtime_demo.gif', writer=writer, dpi=100)
print("✓ Animation saved as 'task5_realtime_demo.gif'")

print("\n✓ Creating static comparison...")

fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))
fig2.patch.set_facecolor('white')
fig2.suptitle(f'Task 5: {FILTER.upper()} Filter Result', 
              fontsize=14, fontweight='bold')

axes2[0].imshow(original, cmap='gray', vmin=0, vmax=255)
axes2[0].set_title('Original', fontsize=11)
axes2[0].axis('off')

axes2[1].imshow(noisy, cmap='gray', vmin=0, vmax=255)
axes2[1].set_title('Noisy Input', fontsize=11)
axes2[1].axis('off')

axes2[2].imshow(output, cmap='gray', vmin=0, vmax=255)
axes2[2].set_title(f'Filtered ({FILTER.upper()})', fontsize=11)
axes2[2].axis('off')

plt.tight_layout()
plt.savefig('task5_result.png', dpi=150, bbox_inches='tight')
print("✓ Static result saved as 'task5_result.png'")


plt.show()