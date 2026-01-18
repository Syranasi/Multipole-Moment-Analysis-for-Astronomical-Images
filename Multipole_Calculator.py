"""
-----------------------------------------------------------------------------------
Title: Multipole Moment Analysis GUI for Astronomical Images
Author: Sujith Ranasinghe & Denis Leahy
Date: 2025-07-22
Contact: syranasi@ucalgary.ca, syran3@hotmail.com, leahy@ucalgary.ca

Description:
    This Python program provides a graphical user interface (GUI) for loading, 
    processing, and analyzing astronomical images (FITS). 
    It performs multipole moment calculations using multiple methods, 
    including original polynomial basis and r-weighted Gram-Schmidt polynomials. 
    The program supports background subtraction, circular masking, source removal, 
    and includes error estimation using Monte Carlo simulations.

Features:
    - Load and preprocess astronomical images
    - Calculate multipole moments and power ratios (P[n][m], P_rad, P_ang)
    - Classic multipole moment calculations with background subtraction and masking
    - Monte Carlo error estimation for power ratios
    - Real-time stopwatch for calculation timing
    - Export processed images and save results to text files
    - Interactive GUI with plotting and user controls

Dependencies:
    - Python 3.x
    - numpy
    - matplotlib
    - tkinter
    - astropy (if FITS file handling is included elsewhere)
    - threading
    - time
    - math

Usage:
    Run the script to open the GUI window. Use the interface to load images, 
    perform analyses, visualize results, and export data.

-----------------------------------------------------------------------------------
"""


import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from astropy.io import fits
import math
import re
import time
import threading
from matplotlib.patches import Rectangle
import warnings
from astropy.io.fits.verify import VerifyWarning
warnings.filterwarnings("ignore", category=VerifyWarning, module="astropy.io.fits.hdu.image")


class CenteredMomentGUI:
    def __init__(self, master):
        self.master = master
        self.dragging = False  
        self.drag_start = None 
        self.master.title("Multipole Calculator")
        self.master.geometry("1780x1035")

        # Register validation command once for numeric inputs
        vcmd = (master.register(self.validate_numeric), '%P')

        # ====== Core Data Containers ======
        self.array1 = None  # Image data array
        self.original_fits_image = None  # Copy of original image (before any processing)

        # ====== Core Variables ======
        self.Tbg = tk.DoubleVar()             # Background level
        self.Rmax = tk.IntVar()               # Radius for moment method
        self.RmaxCC = tk.IntVar()             # Radius for classic method
        self.mask_radius = tk.IntVar()        # Radius for circular mask
        self.mask_radius.trace_add("write", lambda *args: self.auto_set_rmax())  # Auto update Rmax
        self.use_mask = tk.BooleanVar(value=True)  # Toggle for circular mask

        # File status & display labels
        self.file_name = tk.StringVar(value="No file loaded")
        self.default_mask_radius = tk.StringVar(value="")  # Suggested mask
        self.min_radius_value = tk.StringVar(value="")     # Min R display for classic method

        # ====== Point Source Removal Variables ======
        self.remove_sources_mode = tk.BooleanVar(value=False)
        self.mean_val = tk.DoubleVar(value=0)  # Mean for Gaussian noise

        self.std_val = tk.DoubleVar(value=0)   # Std dev for Gaussian noise
        self.selected_sources = []             # List of selected boxes for removal

        # ====== File Controls ======
        tk.Button(master, text="Load Image", command=self.load_image).grid(row=0, column=0, pady=5, padx=10, sticky='w')
        tk.Button(master, text="Unload Image", command=self.unload_image).grid(row=1, column=1, pady=5, padx=10, sticky='w')
        self.filename_label = tk.Label(master, textvariable=self.file_name, fg="green")
        self.filename_label.grid(row=0, column=1, columnspan=2, pady=5, padx=10, sticky='w')

        # ====== Background and Mask Settings ======
        tk.Label(master, text="Background:").grid(row=2, column=0, pady=5, padx=10, sticky='w')
        self.bg_entry = tk.Entry(master, width=10, validate="key", validatecommand=vcmd)
        self.bg_entry.grid(row=2, column=1, pady=5, padx=10, sticky='w')
        self.bg_entry.insert(0, "0.0")
        self.bg_entry.bind("<FocusOut>", lambda e: self.validate_and_set(self.bg_entry, self.Tbg, "Background", float))


        tk.Checkbutton(master, text="Apply Circular Mask", variable=self.use_mask, command=self.toggle_mask_radius).grid(row=3, column=0, pady=5, padx=10, sticky='w')
        tk.Label(master, text="Mask Radius:").grid(row=3, column=1, pady=5, padx=10, sticky='w')
        self.mask_radius_entry = tk.Entry(master, textvariable=self.mask_radius, width=10, validate="key", validatecommand=vcmd)
        self.mask_radius_entry.grid(row=3, column=2, pady=5, padx=10, sticky='w')
        self.mask_radius_entry.config(state='normal')
        tk.Label(master, textvariable=self.default_mask_radius, fg="gray").grid(row=3, column=3, pady=5, padx=10, sticky='w')

        # ====== Point Source Removal ======
        tk.Checkbutton(master, text="Enable Point Source Removal", variable=self.remove_sources_mode, command=self.toggle_source_removal).grid(row=4, column=0, sticky='w', padx=10, pady=5)
        tk.Label(master, text="Mean:").grid(row=5, column=0, sticky='nw')
        self.mean_entry = tk.Entry(master, textvariable=self.mean_val, state='disabled', width=8, validate="key", validatecommand=vcmd)
        self.mean_entry.grid(row=5, column=1, sticky='nw')
        tk.Label(master, text="Std Dev:").grid(row=6, column=0, sticky='nw')
        self.std_entry = tk.Entry(master, textvariable=self.std_val, state='disabled', width=8, validate="key", validatecommand=vcmd)
        self.std_entry.grid(row=6, column=1, sticky='nw')

        self.add_source_btn = tk.Button(master, text="Add Current Box as Source", command=self.add_current_box_source, state='disabled')
        self.add_source_btn.grid(row=7, column=0, pady=5, padx=10, sticky='nw')
        self.remove_sources_btn = tk.Button(master, text="Remove Selected Sources", command=self.remove_sources, state='disabled')
        self.remove_sources_btn.grid(row=7, column=1, pady=5, padx=10, sticky='nw')

        tk.Label(master, text="Selected Sources (x,y,w,h):").grid(row=8, column=0, sticky='w', padx=10, pady=5)
        self.sources_listbox = tk.Listbox(master, height=4, width=40, exportselection=False)
        self.sources_listbox.config(background="lightgray", foreground="gray")
        self.sources_listbox.grid(row=9, column=0, columnspan=5, sticky='w', padx=10)

        # ====== Main Radius Input ======
        tk.Label(master, text="Analysis Radius:").grid(row=10, column=0, pady=5, padx=10, sticky='w')
        tk.Entry(master, textvariable=self.Rmax, width=10, validate="key", validatecommand=vcmd).grid(row=10, column=1, pady=5, padx=10, sticky='w')

        # ====== Multipole Moment Method Selection ======
        self.moment_method = tk.StringVar(value="R-Weighted")
        tk.Label(self.master, text="Moment Method:").grid(row=11, column=0, sticky="w")
        tk.OptionMenu(self.master, self.moment_method,"Original (n,m = 0..3)", "Original", "R-Weighted").grid(row=11, column=1)

        # ====== Moment Calculation Button + Stopwatch ======
        tk.Button(master, text="Calculate", command=self.process_image, fg="red").grid(row=11, column=2, columnspan=2, pady=10, padx=10, sticky='w')
        self.start_time = None
        self.stopwatch_label = tk.Label(master, text="Elapsed Time: 00:00:00.00", fg="blue")
        self.stopwatch_label.grid(row=11, column=3, columnspan=2, sticky='w', padx=10, pady=5)

        # ====== Results Display ======
        tk.Label(master, text="Box Pixel Stats:").grid(row=5, column=3, rowspan = 2, columnspan=2, sticky='w', padx=10)
        self.stats_text = tk.Text(master, height=8, width=20, highlightbackground="lime green", highlightthickness=2)
        self.stats_text.grid(row=6, column=3, rowspan=4, columnspan=4, padx=10, pady=5, sticky='w')

        tk.Label(master, text="P[n][m] Values:").grid(row=14, column=0, columnspan=2, sticky='w', padx=10)
        self.result_text = tk.Text(master, height=29, width=30)
        self.result_text.grid(row=15, column=0, rowspan= 6, columnspan=3, padx=10, pady=5, sticky='w')

        tk.Label(master, text="P_rad and P_ang Values:").grid(row=14, column=2, columnspan=2, sticky='w', padx=10)
        self.result_text2 = tk.Text(master, height=15, width=30)
        self.result_text2.grid(row=15, column=2, columnspan=2, padx=10, pady=5, sticky='w')

        tk.Button(master, text="Export Image", command=self.export_processed_image).grid(row=16, column=2, rowspan= 1, columnspan=2, pady=10, padx=10, sticky='w')

        # ====== Display Settings ======
        self.colormap = tk.StringVar(value='inferno')
        colormap_options = ['inferno', 'grey', 'viridis', 'plasma', 'magma', 'cividis']
        tk.Label(master, text="Color map").grid(row=2, column=3, sticky='w', padx=10, pady=5)
        self.colormap_optionmenu = tk.OptionMenu(master, self.colormap, *colormap_options, command=self.update_colormap)
        self.colormap_optionmenu.grid(row=2, column=4, sticky='w')

        self.display_scale = tk.StringVar(value='linear')
        display_scale_options = ['linear', 'log', 'sqrt', 'squared']
        tk.Label(master, text="Display Scale").grid(row=0, column=3, sticky='w', padx=10, pady=5)
        self.display_scale_optionmenu = tk.OptionMenu(master, self.display_scale, *display_scale_options, command=self.update_colormap)
        self.display_scale_optionmenu.grid(row=0, column=4, sticky='w')

        self.invert_display = tk.BooleanVar(value=False)
        self.invert_checkbox = tk.Checkbutton(master, text="Invert Display", variable=self.invert_display, command=self.update_colormap)
        self.invert_checkbox.grid(row=1, column=4, sticky='w')

        # Disable display controls on load
        self.colormap_optionmenu.config(state="disabled")
        self.display_scale_optionmenu.config(state="disabled")
        self.invert_checkbox.config(state="disabled")
                    


        tk.Button(master, text="Save Results", command=self.save_results).grid(row=17, column=2, rowspan= 2, columnspan=2, padx=10, pady=5, sticky='w')

        # ====== Classic Power Ratio Method ======
        tk.Label(master, text="Power Ratio Method", font=("TkDefaultFont", 11), fg="blue").grid(row=0, column=6, columnspan=2, sticky='w', padx=10, pady=(10, 0))
        tk.Button(master, text="Calculate Min Radius", command=self.calculate_min_radius).grid(row=1, column=6, pady=10, padx=10, sticky='w')
        tk.Label(master, text="Min Radius:").grid(row=2, column=6, sticky='w', padx=5)
        tk.Label(master, textvariable=self.min_radius_value).grid(row=2, column=7, sticky='w', padx=5)
        tk.Label(master, text="Analysis Radius:").grid(row=3, column=6, pady=5, padx=10, sticky='w')
        tk.Entry(master, textvariable=self.RmaxCC, width=10, validate="key", validatecommand=vcmd).grid(row=3, column=7, pady=5, padx=10, sticky='w')
        tk.Button(master, text="Calculate Power Ratios", command=self.calculate_classic_multipoles, fg="red").grid(row=4, column=6, columnspan=2, pady=10, padx=10, sticky='w')
        tk.Label(master, text="Results:").grid(row=5, column=6, sticky='w', padx=10)
        self.result_text3 = tk.Text(master, height=10, width=50)
        self.result_text3.grid(row=6, column=6, columnspan=3, rowspan=4, padx=10, pady=5, sticky='w')

        # ====== Monte Carlo Error Estimation ======
        tk.Label(master, text="Noise μ (mean):").grid(row=10, column=6, sticky='w', padx=10)
        self.mu_error = tk.DoubleVar(value=0.0)
        tk.Entry(master, textvariable=self.mu_error, width=10, validate="key", validatecommand=vcmd).grid(row=10, column=7, sticky='w')

        tk.Label(master, text="Noise σ (std dev):").grid(row=10, column=8, sticky='w', padx=10)
        self.std_error = tk.DoubleVar(value=0.0)
        tk.Entry(master, textvariable=self.std_error, width=10, validate="key", validatecommand=vcmd).grid(row=10, column=9, sticky='w')

        tk.Button(master, text="Estimate Errors", command=self.run_error_estimation_thread, fg='red').grid(row=11, column=6, columnspan=2, padx=10, pady=5, sticky='w')
        self.abort_error_calc = threading.Event()
        tk.Button(master, text="Abort Errors", command=self.abort_error_calculation, fg='red').grid(row=11, column=7, padx=5, pady=5, sticky='w')

        self.error_start_time = None
        self.error_stopwatch_label = tk.Label(master, text="Elapsed Time: 00:00:00.00", fg="purple")
        self.error_stopwatch_label.grid(row=11, column=8, columnspan=2, sticky='w', padx=10, pady=5)

        self.monte_carlo_text = tk.Text(master, height=2, width=50)
        self.monte_carlo_text.grid(row=12, column=6, columnspan=3, padx=10, pady=5, sticky='w')

        # ====== Internal Plotting Setup ======
        self.canvas1 = None
        self.canvas2 = None
        self.canvas3 = None
        self.init_blank_plots()

        # ====== Event Binding IDs and Box Settings ======
        self.scroll_cid = None
        self.press_cid = None
        self.release_cid = None
        self.motion_cid = None
        self.rect_patch = None
        self.start_xy = None
        self.box_width = 10
        self.box_height = 10

    def validate_numeric(self, proposed_value):
        """Allow empty string or valid float including scientific notation partial inputs."""
        if proposed_value == "":
            return True  # Allow empty (user clearing)
        # regex pattern allowing scientific notation partial inputs
        sci_pattern = r'^-?(\d+)?(\.?(\d*)?)?([eE]([+-]?(\d*)?)?)?$'
        if re.match(sci_pattern, proposed_value):
            return True
        else:
            return False

    def validate_and_set(self, entry_widget, var, name, cast_type=float):
        """Check input after focus loss; if invalid, show error and reset entry."""
        value = entry_widget.get()
        try:
            val = cast_type(value)
            var.set(val)
        except ValueError:
            messagebox.showerror("Invalid Input", f"{name} must be a valid number. You entered: '{value}'")
            entry_widget.delete(0, tk.END)
            entry_widget.insert(0, str(var.get()))



    def init_blank_plots(self):
        # Create a white dummy image as placeholder
        blank_img = np.ones((100, 100))  # white square (pixel value = 1)

        # Remove any previously drawn canvases
        for canvas in [self.canvas1, self.canvas2, self.canvas3]:
            if canvas:
                canvas.get_tk_widget().destroy()

        # === First plot: Original Image ===
        fig1, ax1 = plt.subplots(figsize=(5, 5))
        ax1.imshow(blank_img, cmap='gray', origin='lower')
        ax1.set_title("Original Image")
        ax1.axis('off')
        self.canvas1 = FigureCanvasTkAgg(fig1, master=self.master)
        self.canvas1.draw()
        self.canvas1.get_tk_widget().grid(row=0, column=5, rowspan=13, padx=10, pady=5, sticky='n')

        # === Second plot: Final Processed Image ===
        fig2, ax2 = plt.subplots(figsize=(5, 5))
        ax2.imshow(blank_img, cmap='gray', origin='lower')
        ax2.set_title("Final Image")
        ax2.axis('off')
        self.canvas2 = FigureCanvasTkAgg(fig2, master=self.master)
        self.canvas2.draw()
        self.canvas2.get_tk_widget().grid(row=13, column=5, rowspan=12, padx=10, pady=5, sticky='n')

        # === Third plot: Final Power Ratio Image ===
        fig3, ax3 = plt.subplots(figsize=(5, 5))
        ax3.imshow(blank_img, cmap='gray', origin='lower')
        ax3.set_title("Final Image (Power Ratio Method)")
        ax3.axis('off')
        self.canvas3 = FigureCanvasTkAgg(fig3, master=self.master)
        self.canvas3.draw()
        self.canvas3.get_tk_widget().grid(row=13, column=6, columnspan=4, rowspan=12, padx=10, pady=5, sticky='n')

    def load_image(self):
        # Prompt user to select a FITS or TXT file
        file_path = filedialog.askopenfilename(
                filetypes=[
                    ("FITS files", "*.fits"),
                    ("FITS files", "*.fit"),
                    ("FITS files", "*.fts"),
                    ("Text files", "*.txt"),
                    ("All files", "*.*"),
                ]
        )

        if file_path:
            try:
                ext = file_path.lower()

                # Load FITS-type file
                if ext.endswith((".fits", ".fit", ".fts")):
                    with fits.open(file_path) as hdul:
                        self.array1 = hdul[0].data.astype(float)
                        self.original_fits_image = self.array1.copy()

                # Load plain text file
                elif ext.endswith(".txt"):
                    self.array1 = np.loadtxt(file_path)
                    self.original_fits_image = self.array1.copy()
                
                # Unsupported file
                else:
                    messagebox.showerror("Invalid File", "Unsupported file type selected.")
                    return

            except Exception as e:
                # Handle errors while loading file
                messagebox.showerror("File Load Error", f"Could not load file.\n\nError: {e}")
                return

            # ===== Reset Error-Related Inputs and Labels =====
            self.mu_error.set("0")
            self.std_error.set("0")
            self.monte_carlo_text.delete(1.0, tk.END)
            self.error_stopwatch_label.config(text="Elapsed Time: 00:00:00.00")

            # ===== Update GUI with File Info =====
            self.file_name.set(f"Loaded File: {file_path.split('/')[-1]}")

            # ===== Set Mask Radius to Default Value Based on Image Size =====
            finaly, finalx = self.array1.shape
            default_radius = min(finalx, finaly) // 2
            self.mask_radius.set(default_radius)
            self.default_mask_radius.set(f"Suggested: {default_radius}")

            # ===== Notify User and Initialize Display =====
            messagebox.showinfo("Image Loaded", "File loaded successfully.")
            self.plot_images(np.zeros_like(self.array1), finalx // 2, finaly // 2, 1)

    def unload_image(self):
        # Clear loaded image arrays
        self.array1 = None
        self.original_fits_image = None

        # Reset file display
        self.file_name.set("No file loaded")

        # Clear all result text boxes
        self.result_text.delete(1.0, tk.END)
        self.result_text2.delete(1.0, tk.END)
        self.result_text3.delete(1.0, tk.END)
        self.stats_text.delete(1.0, tk.END)

        # Reset default mask radius and user inputs
        self.default_mask_radius.set("")
        self.Tbg.set(0.0)
        self.Rmax.set(0)
        self.RmaxCC.set(0)
        self.min_radius_value.set("")

        # Clear radius entry widget if it exists
        if hasattr(self, 'radius_entry'):
            self.radius_entry.delete(0, tk.END)
            self.radius_entry.insert(0, "0")

        self.mask_radius.set(0)

        # Reset point source removal controls and clear selection list
        self.remove_sources_mode.set(False)
        self.selected_sources.clear()
        self.sources_listbox.delete(0, tk.END)
        self.toggle_source_removal()  # Ensures GUI reflects disabled state

        # Remove any existing image canvases from the GUI
        if self.canvas1:
            self.canvas1.get_tk_widget().destroy()
            self.canvas1 = None
        if self.canvas2:
            self.canvas2.get_tk_widget().destroy()
            self.canvas2 = None
        if self.canvas3:
            self.canvas3.get_tk_widget().destroy()
            self.canvas3 = None

        # Disable display controls on load
        self.colormap_optionmenu.config(state="disabled")
        self.display_scale_optionmenu.config(state="disabled")
        self.invert_checkbox.config(state="disabled")

        # Clear power-ratio image processing variables
        self.classic_processed_image = None
        self.classic_centroid = None
        self.classic_radius = None

        # Reset stopwatch and display
        self.stopwatch_label.config(text="Elapsed Time: 00:00:00.00")
        self.start_time = None

        # Reset noise inputs
        self.mu_error.set(0.0)
        self.std_error.set(0.0)

        # Clear Monte Carlo text result
        self.monte_carlo_text.delete(1.0, tk.END)

        # Reset error stopwatch display
        self.error_stopwatch_label.config(text="Error Elapsed: 00:00:00.00")
        self.error_start_time = None

        # Reinitialize blank image panels
        self.init_blank_plots()

        # Refresh the GUI immediately
        self.master.update_idletasks()

    def toggle_mask_radius(self):
        # Enable or disable mask radius input depending on the checkbox
        state = 'normal' if self.use_mask.get() else 'disabled'
        self.mask_radius_entry.config(state=state)

    def toggle_source_removal(self):
        # Toggle controls based on whether source removal is enabled
        enabled = self.remove_sources_mode.get()

        # Enable or disable the input fields and buttons accordingly
        self.mean_entry.config(state='normal' if enabled else 'disabled')
        self.std_entry.config(state='normal' if enabled else 'disabled')
        self.add_source_btn.config(state='normal' if enabled else 'disabled')
        self.remove_sources_btn.config(state='normal' if enabled else 'disabled')

        if enabled:
            # Enable listbox with normal colors
            self.sources_listbox.config(state='normal', background='white', foreground='black')
        else:
            # Disable listbox and reset selected sources
            self.sources_listbox.config(state='disabled', background='lightgray', foreground='gray')
            self.selected_sources.clear()  # Remove stored sources
            self.sources_listbox.delete(0, tk.END)  # Clear listbox

    def update_box_stats(self):
        # Return if image or box hasn't been initialized
        if self.original_fits_image is None or self.rect_patch is None:
            return

        # Get region bounds and ensure they are within array
        x = int(self.rect_patch.get_x())
        y = int(self.rect_patch.get_y())
        w = int(self.rect_patch.get_width())
        h = int(self.rect_patch.get_height())
        arr = self.original_fits_image
        x1, x2 = max(0, x), min(arr.shape[1], x + w)
        y1, y2 = max(0, y), min(arr.shape[0], y + h)

        # Extract selected region
        region = arr[y1:y2, x1:x2]

        # Clear stats output
        self.stats_text.delete(1.0, tk.END)

        # If region is empty, notify and exit
        if region.size == 0:
            self.stats_text.insert(tk.END, "Empty region.\n")
            return

        # Display bounding box coordinates and pixel stats
        self.stats_text.insert(tk.END, f"X: {x1} to {x2}\nY: {y1} to {y2}\n")
        self.stats_text.insert(tk.END, f"Size: {self.box_width} × {self.box_height} px\n")
        self.stats_text.insert(tk.END, f"Sum: {np.sum(region):.3e}\n")
        self.stats_text.insert(tk.END, f"Min: {np.min(region):.3e}\n")
        self.stats_text.insert(tk.END, f"Max: {np.max(region):.3e}\n")
        self.stats_text.insert(tk.END, f"Mean: {np.mean(region):.3e}\n")
        self.stats_text.insert(tk.END, f"Std Dev: {np.std(region):.3e}\n")

    def add_current_box_source(self):
        # Get current box coordinates and dimensions from the drawn rectangle
        x = int(self.rect_patch.get_x())
        y = int(self.rect_patch.get_y())
        w = int(self.rect_patch.get_width())
        h = int(self.rect_patch.get_height())

        # Store the box information for future processing
        self.selected_sources.append((x, y, w, h))

        # Display this box in the listbox for user reference
        self.sources_listbox.insert(tk.END, f"({x}, {y}, {w}, {h})")

        # Notify user that the box was added
        messagebox.showinfo("Source Added", f"Added source box at ({x},{y}) size {w}x{h}")

    def remove_sources(self):
        # Check if image is loaded
        if self.array1 is None:
            messagebox.showerror("Error", "Please load and process an image first.")
            return

        try:
            # Validate mean and std dev inputs
            mean = float(self.mean_entry.get())
            std = float(self.std_entry.get())
            if mean < 0 or std <= 0:
                messagebox.showerror("Error", "Mean should be ≥ 0 and Standard Deviation should be > 0.")
                return
        except ValueError:
            messagebox.showerror("Error", "Enter valid numeric values for mean and standard deviation.")
            return

        # Apply background subtraction
        Tbg = self.Tbg.get()
        Rmax = self.Rmax.get()
        array2 = np.maximum(0, self.array1 - Tbg)

        # Determine center of the image
        Xc = array2.shape[1] // 2
        Yc = array2.shape[0] // 2

        # Apply circular mask if enabled
        if self.use_mask.get():
            array2 = self.apply_circular_mask(array2, Xc, Yc, self.mask_radius.get())

        # Replace selected source regions with random Gaussian noise
        for x, y, w, h in self.selected_sources:
            x1, x2 = max(0, x), min(array2.shape[1], x + w)
            y1, y2 = max(0, y), min(array2.shape[0], y + h)
            sub_shape = array2[y1:y2, x1:x2].shape
            array2[y1:y2, x1:x2] = np.random.normal(loc=mean, scale=std, size=sub_shape)

        # Save processed image
        self.processed_image = array2.copy()

        # Show image and update moments based on selected method
        self.plot_images(array2, Xc, Yc, Rmax)
        method = self.moment_method.get()
        if method == "Original (n,m = 0..3)":
            self.calculate_moments_original(array2, Xc, Yc, Rmax, 4)
        elif method == "Original":
            self.calculate_moments_original(array2, Xc, Yc, Rmax, 6)           
        else:
            self.calculate_moments_rweighted(array2, Xc, Yc, Rmax)

    def apply_circular_mask(self, array, center_x, center_y, radius):
        # Generate a grid of coordinates for the array
        yy, xx = np.indices(array.shape)

        # Compute radial distance of each pixel from the center
        rr = np.sqrt((xx - center_x) ** 2 + (yy - center_y) ** 2)

        # Copy original image and zero out values outside the mask radius
        masked = np.copy(array)
        masked[rr > radius] = 0

        return masked

    def auto_set_rmax(self):
        # Do nothing if no image is loaded
        if self.array1 is None:
            return

        try:
            # Get user background and mask radius
            Tbg = self.Tbg.get()
            mask_r = self.mask_radius.get()

            # Subtract background from image
            array2 = np.maximum(0, self.array1 - Tbg)

            # Calculate image center
            finaly, finalx = array2.shape
            Xc = finalx // 2
            Yc = finaly // 2

            # Apply circular mask if enabled
            if self.use_mask.get():
                array2 = self.apply_circular_mask(array2, Xc, Yc, mask_r)

            # Get coordinates of non-zero pixels
            non_zero = np.argwhere(array2 != 0)
            if len(non_zero) == 0:
                return  # No valid pixels to analyze

            # Calculate maximum radial distance from center
            max_dist = np.max(np.linalg.norm(non_zero - np.array([Yc, Xc]), axis=1))
            self.Rmax.set(int(np.ceil(max_dist)))  # Set it as integer value

        except Exception:
            # Ignore any errors silently
            pass

    def process_image(self):
        # Ensure an image is loaded before processing
        if self.array1 is None:
            messagebox.showerror("Error", "No image loaded!")
            return

        # Start stopwatch
        self.start_time = time.time()
        self.update_stopwatch()

        # Get background and radius values
        Tbg = self.Tbg.get()
        Rmax = self.Rmax.get()

        # Validate inputs
        if Rmax <= 0:
            messagebox.showerror("Invalid Input", "Analysis Radius (Rmax) must be greater than zero.")
            return
        if Tbg < 0:
            messagebox.showerror("Invalid Input", "Background Temperature (Tbg) cannot be negative.")
            return

        # Subtract background and clip at zero
        array2 = np.maximum(0, self.array1 - Tbg)

        # Compute image center
        finaly, finalx = array2.shape
        Xc = finalx // 2
        Yc = finaly // 2

        # Apply mask if enabled
        if self.use_mask.get():
            array2 = self.apply_circular_mask(array2, Xc, Yc, self.mask_radius.get())

        # Save processed image for further use
        self.processed_image = array2.copy()

        # Display the result on the canvas
        self.plot_images(array2, Xc, Yc, Rmax)

        # Launch multipole moment calculation in background
        method = self.moment_method.get()
        if method == "Original (n,m = 0..3)":
            threading.Thread(target=self.calculate_moments_original, args=(array2, Xc, Yc, Rmax,4), daemon=True).start()
        elif method == "Original":
            threading.Thread(target=self.calculate_moments_original, args=(array2, Xc, Yc, Rmax,6), daemon=True).start()
        else:  # Default is "R-Weighted"
            threading.Thread(target=self.calculate_moments_rweighted, args=(array2, Xc, Yc, Rmax), daemon=True).start()


    def plot_images(self, processed, Xc, Yc, Rmax):
        # Reset dragging state for interactive region
        self.dragging = False
        self.drag_start = None

        # Clear any existing canvases before redrawing
        if self.canvas1:
            self.canvas1.get_tk_widget().destroy()
        if self.canvas2:
            self.canvas2.get_tk_widget().destroy()

        cmap = self.colormap.get()      # Colormap selection (e.g. gray, inferno, etc.)
        scale = self.display_scale.get()  # Scaling method (log, sqrt, etc.)

        # === First figure: Original Image ===
        fig1, ax1 = plt.subplots(figsize=(5, 5))
        image1 = np.copy(self.original_fits_image)
        image1[image1 < 0] = 0

        # Apply intensity scaling to the original image
        if scale == 'log':
            max1 = np.max(image1)
            image1 = np.log1p(image1 / max1 * 10) if max1 > 0 else image1
        elif scale == 'sqrt':
            image1 = np.sqrt(image1)
        elif scale == 'squared':
            image1 = np.square(image1)

        # Normalize to [0, 1] and optionally invert display
        image1 = (image1 - np.min(image1)) / (np.max(image1) - np.min(image1) + 1e-8)
        if self.invert_display.get():
            image1 = 1 - image1

        ax1.imshow(image1, cmap=cmap, origin='lower', vmin=0, vmax=1)
        ax1.set_title("Original Image")

        # Draw interactive green box at image center
        center_x = image1.shape[1] // 2
        center_y = image1.shape[0] // 2
        self.rect_patch = Rectangle((center_x - 5, center_y - 5), self.box_width, self.box_height,
                                    linewidth=2, edgecolor='lime', facecolor='none')
        ax1.add_patch(self.rect_patch)

        # === Mouse interaction handlers for zooming and dragging ===
        def on_scroll(event):
            if event.inaxes != ax1:
                return
            scale = 1.1 if event.step > 0 else 0.9
            self.box_width = max(1, round(self.box_width * scale))
            self.box_height = max(1, round(self.box_height * scale))
            cx = self.rect_patch.get_x() + self.rect_patch.get_width() / 2
            cy = self.rect_patch.get_y() + self.rect_patch.get_height() / 2
            self.rect_patch.set_width(self.box_width)
            self.rect_patch.set_height(self.box_height)
            self.rect_patch.set_xy((cx - self.box_width / 2, cy - self.box_height / 2))
            self.update_box_stats()
            self.canvas1.draw()

        def on_press(event):
            if event.inaxes != ax1:
                return
            contains, _ = self.rect_patch.contains(event)
            if contains:
                self.dragging = True
                self.drag_start = (event.xdata, event.ydata)

        def on_release(event):
            self.dragging = False
            self.drag_start = None

        def on_motion(event):
            if not self.dragging or event.xdata is None or event.ydata is None:
                return
            dx = event.xdata - self.drag_start[0]
            dy = event.ydata - self.drag_start[1]
            new_x = self.rect_patch.get_x() + dx
            new_y = self.rect_patch.get_y() + dy

            # Ensure rectangle stays inside image bounds
            new_x = max(0, min(new_x, self.original_fits_image.shape[1] - self.rect_patch.get_width()))
            new_y = max(0, min(new_y, self.original_fits_image.shape[0] - self.rect_patch.get_height()))

            self.rect_patch.set_x(new_x)
            self.rect_patch.set_y(new_y)
            self.drag_start = (event.xdata, event.ydata)
            self.update_box_stats()
            self.canvas1.draw()

        # Connect mouse events
        self.canvas1 = FigureCanvasTkAgg(fig1, master=self.master)
        self.scroll_cid = fig1.canvas.mpl_connect("scroll_event", on_scroll)
        self.press_cid = fig1.canvas.mpl_connect("button_press_event", on_press)
        self.release_cid = fig1.canvas.mpl_connect("button_release_event", on_release)
        self.motion_cid = fig1.canvas.mpl_connect("motion_notify_event", on_motion)

        self.update_box_stats()  # Show initial stats

        # === Second figure: Final Processed Image ===
        fig2, ax2 = plt.subplots(figsize=(5, 5))
        image2 = np.copy(processed)

        # Apply selected scaling
        if scale == 'log':
            max2 = np.max(image2)
            image2 = np.log1p(image2 / max2 * 10) if max2 > 0 else image2
        elif scale == 'sqrt':
            image2 = np.sqrt(image2)
        elif scale == 'squared':
            image2 = np.square(image2)

        image2 = (image2 - np.min(image2)) / (np.max(image2) - np.min(image2) + 1e-8)
        if self.invert_display.get():
            image2 = 1 - image2

        ax2.imshow(image2, cmap=cmap, origin='lower', vmin=0, vmax=1)
        # Overlay analysis circle and center marker
        c = plt.Circle((Xc, Yc), Rmax, color='r', fill=False)
        ax2.add_artist(c)
        ax2.plot(Xc, Yc, marker='o', color='limegreen', markersize=8)
        ax2.set_title("Final Image")

        # Place both canvases in the GUI
        self.canvas1.draw()
        self.canvas1.get_tk_widget().grid(row=0, column=5, rowspan=13, padx=10, pady=5)
        self.canvas2 = FigureCanvasTkAgg(fig2, master=self.master)
        self.canvas2.draw()
        self.canvas2.get_tk_widget().grid(row=13, column=5, rowspan=12, padx=10, pady=5)

        plt.close(fig1)
        plt.close(fig2)

    def calculate_moments_original(self, array, Xc, Yc, Rmax, z):
        size = 2 * Rmax + 1  # Dimension of the square region around the center
        a = [[0]*z for _ in range(z)]  # Cosine coefficients
        b = [[0]*z for _ in range(z)]  # Sine coefficients
        P = [[0]*z for _ in range(z)]  # Power moments

        coefn0 = 1./np.sqrt(2*np.pi)   # Normalization for m=0
        coef = 1./np.sqrt(np.pi)       # Normalization for m>0

        # Define orthogonal radial polynomials (Legendre-like) up to order n=3
        def poly(n, x):
            if n == 0:   return 1
            elif n == 1: return (2*x - 1) * np.sqrt(3)
            elif n == 2: return (6*x**2 - 6*x + 1) * np.sqrt(5)
            elif n == 3: return (20*x**3 - 30*x**2 + 12*x - 1) * np.sqrt(7)
            elif n == 4: return (70*x**4 - 140*x**3 + 90*x**2 - 20*x + 1)*np.sqrt(9)
            elif n == 5: return (252*x**5 - 630*x**4 + 560*x**3 - 210*x**2 + 30*x - 1)*np.sqrt(11) 
            return 0

        # Iterate over a square patch centered at (Xc, Yc)
        for i in range(size):
            for j in range(size):
                Y = Yc - Rmax + i
                X = Xc - Rmax + j
                # Ensure within bounds of image
                if 0 <= X < array.shape[1] and 0 <= Y < array.shape[0]:
                    Sigma = array[Y, X]
                    R = np.sqrt((X - Xc)**2 + (Y - Yc)**2) / Rmax  # Normalize radius
                    Phi = math.atan2(Y - Yc, X - Xc)
                    for n in range(z):
                        for m in range(z):
                            poly_val = poly(n, R)
                            cos = math.cos(m*Phi)*coef if m > 0 else coefn0
                            sin = math.sin(m*Phi)*coef
                            term = Sigma * poly_val / R if R > 0 else 0
                            a[n][m] += term * cos
                            b[n][m] += term * sin

        # Normalize and compute power ratios
        for n in range(z):
            for m in range(z):
                a[n][m] /= Rmax**2
                b[n][m] /= Rmax**2
                P[n][m] = (a[n][m]**2 + b[n][m]**2) / (a[0][0]**2) if a[0][0] != 0 else 0

        # Compute radial and angular power distributions
        P_rad = [sum(P[n]) for n in range(z)]
        P_ang = [sum(P[n][m] for n in range(z)) for m in range(z)]

        # Display results
        self.result_text.delete(1.0, tk.END)
        self.result_text2.delete(1.0, tk.END)

        for n in range(z):
            for m in range(z):
                self.result_text.insert(tk.END, f"P[{n}][{m}] = {P[n][m]:.6f}\n")

        self.result_text2.insert(tk.END, "P_rad values:\n")
        for n in range(z):
            self.result_text2.insert(tk.END, f"P_rad[{n}] = {P_rad[n]:.5f}\n")

        self.result_text2.insert(tk.END, "\nP_ang values:\n")
        for m in range(z):
            self.result_text2.insert(tk.END, f"P_ang[{m}] = {P_ang[m]:.5f}\n")

        # Stop the stopwatch
        if self.start_time is not None:
            elapsed = time.time() - self.start_time
            h = int(elapsed // 3600)
            m = int((elapsed % 3600) // 60)
            s = elapsed % 60
            self.stopwatch_label.config(text=f"Final Elapsed Time: {h:02}:{m:02}:{s:05.2f}")
            self.start_time = None

        # Enable display controls after calculation
        self.colormap_optionmenu.config(state="normal")
        self.display_scale_optionmenu.config(state="normal")
        self.invert_checkbox.config(state="normal")

    def calculate_moments_rweighted(self, array, Xc, Yc, Rmax):
        size = 2 * Rmax + 1
        a = [[0]*6 for _ in range(6)]  # Cosine coefficients
        b = [[0]*6 for _ in range(6)]  # Sine coefficients
        P = [[0]*6 for _ in range(6)]  # Power moments

        coefn0 = 1./np.sqrt(2*np.pi)
        coef = 1./np.sqrt(np.pi)

        # Define a set of orthogonal radial polynomials (Gram-Schmidt derived)
        def poly(n, x):
            g0 = np.sqrt(2)
            g1 = 6 * (x - (np.sqrt(2)/3) * g0)
            g2 = 10*np.sqrt(6) * (x**2 - (np.sqrt(2)/4) * g0 - (1/5) * g1)
            g3 = 10*7*np.sqrt(2) * (x**3 - (np.sqrt(2)/5) * g0 - (1/5) * g1 - (np.sqrt(6)/(5*7)) * g2)
            g4 = 2*7*9*np.sqrt(10) * (x**4 - (np.sqrt(2)/(2*3))*g0 - (4/(3*7))*g1 - (np.sqrt(6)/(4*7))*g2 - (np.sqrt(2)/(7*9))*g3)
            g5 = 11*7*4*3*np.sqrt(3) * (x**5 - (np.sqrt(2)/7)*g0 - (5/(7*4))*g1 - (5*np.sqrt(6)/(2*7*9))*g2 - (np.sqrt(2)/(7*6))*g3 - (np.sqrt(23*2)/(3*5*6*11*1.000888))*g4)

            if n == 0: return g0
            elif n == 1: return g1
            elif n == 2: return g2
            elif n == 3: return g3
            elif n == 4: return g4
            elif n == 5: return g5
            return 0

        # Loop over square patch around center
        for i in range(size):
            for j in range(size):
                Y = Yc - Rmax + i
                X = Xc - Rmax + j
                if 0 <= X < array.shape[1] and 0 <= Y < array.shape[0]:
                    Sigma = array[Y, X]
                    R = np.sqrt((X - Xc)**2 + (Y - Yc)**2) / Rmax
                    Phi = math.atan2(Y - Yc, X - Xc)
                    for n in range(6):
                        for m in range(6):
                            poly_val = poly(n, R)
                            cos = math.cos(m*Phi)*coef if m > 0 else coefn0
                            sin = math.sin(m*Phi)*coef
                            term = Sigma * poly_val / R if R > 0 else 0
                            a[n][m] += term * cos
                            b[n][m] += term * sin

        # Normalize and compute power moments
        for n in range(6):
            for m in range(6):
                a[n][m] /= Rmax**2
                b[n][m] /= Rmax**2
                P[n][m] = (a[n][m]**2 + b[n][m]**2) / (a[0][0]**2) if a[0][0] != 0 else 0

        # Compute radial and angular power sums
        P_rad = [sum(P[n]) for n in range(6)]
        P_ang = [sum(P[n][m] for n in range(6)) for m in range(6)]

        # Display results
        self.result_text.delete(1.0, tk.END)
        self.result_text2.delete(1.0, tk.END)

        for n in range(6):
            for m in range(6):
                self.result_text.insert(tk.END, f"P[{n}][{m}] = {P[n][m]:.6f}\n")

        self.result_text2.insert(tk.END, "P_rad values:\n")
        for n in range(6):
            self.result_text2.insert(tk.END, f"P_rad[{n}] = {P_rad[n]:.5f}\n")

        self.result_text2.insert(tk.END, "\nP_ang values:\n")
        for m in range(6):
            self.result_text2.insert(tk.END, f"P_ang[{m}] = {P_ang[m]:.5f}\n")

        # Stop stopwatch and display time
        if self.start_time is not None:
            elapsed = time.time() - self.start_time
            h = int(elapsed // 3600)
            m = int((elapsed % 3600) // 60)
            s = elapsed % 60
            self.stopwatch_label.config(text=f"Final Elapsed Time: {h:02}:{m:02}:{s:05.2f}")
            self.start_time = None

        # Enable display controls after calculation
        self.colormap_optionmenu.config(state="normal")
        self.display_scale_optionmenu.config(state="normal")
        self.invert_checkbox.config(state="normal")
            
    def export_processed_image(self):
        # Ensure original image exists before exporting
        if not hasattr(self, 'original_fits_image') or self.original_fits_image is None:
            messagebox.showerror("Error", "No image to export.")
            return

        # Ask user for file path to save
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("All files", "*.*")]
        )
        if not file_path:
            return  # User cancelled save

        # Work on a copy so we don’t overwrite the stored original
        image_to_save = np.copy(self.original_fits_image)

        # Clip negative values to zero
        image_to_save[image_to_save < 0] = 0

        # Determine image center
        Xc = image_to_save.shape[1] // 2
        Yc = image_to_save.shape[0] // 2

        cmap = self.colormap.get()       # Colormap selection (e.g., gray, inferno, etc.)
        scale = self.display_scale.get()  # Scaling method (log, sqrt, squared, etc.)

        # Apply intensity scaling
        if scale == 'log':
            max1 = np.max(image_to_save)
            image_to_save = np.log1p(image_to_save / max1 * 10) if max1 > 0 else image_to_save
        elif scale == 'sqrt':
            image_to_save = np.sqrt(image_to_save)
        elif scale == 'squared':
            image_to_save = np.square(image_to_save)

        # Normalize to [0, 1] and optionally invert display
        image_to_save = (image_to_save - np.min(image_to_save)) / (np.max(image_to_save) - np.min(image_to_save) + 1e-8)
        if self.invert_display.get():
            image_to_save = 1 - image_to_save

        # Plot processed image and save it
        fig, ax = plt.subplots(figsize=(5, 5), dpi=150)
        ax.imshow(image_to_save, cmap=cmap, origin='lower')
        ax.plot(Xc, Yc, marker='o', color='limegreen', markersize=6)
        ax.set_axis_off()
        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

        fig.savefig(file_path, bbox_inches='tight', pad_inches=0)
        plt.close(fig)

        # Notify user
        messagebox.showinfo("Image Exported", f"Image saved to:\n{file_path}")


    def update_stopwatch(self):
        # Only update stopwatch if it has started (start_time is set)
        if self.start_time is not None:
            elapsed = time.time() - self.start_time  # Calculate elapsed time in seconds
            h = int(elapsed // 3600)                 # Hours part
            m = int((elapsed % 3600) // 60)          # Minutes part
            s = elapsed % 60                         # Seconds part (including fractions)
            # Update the stopwatch label with formatted elapsed time
            self.stopwatch_label.config(text=f"Elapsed Time: {h:02}:{m:02}:{s:05.2f}")
            # Schedule this function to run again after 150 ms to keep updating
            self.master.after(150, self.update_stopwatch)

    def update_colormap(self, *args):
        # Update main processed image plot if processed_image exists
        if hasattr(self, 'processed_image') and self.processed_image is not None:
            Xc = self.processed_image.shape[1] // 2   # X center coordinate
            Yc = self.processed_image.shape[0] // 2   # Y center coordinate
            Rmax = self.Rmax.get()                      # Current analysis radius
            self.plot_images(self.processed_image, Xc, Yc, Rmax)  # Replot with new colormap or settings

        # Update classic processed image plot if it exists
        if hasattr(self, 'classic_processed_image') and self.classic_processed_image is not None:
            self.plot_classic_image()
            
    def save_results(self):
        # Open file save dialog with default extension .txt
        file_path = filedialog.asksaveasfilename(defaultextension=".txt",
                                                 filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if not file_path:
            return  # User cancelled save dialog

        try:
            with open(file_path, "w") as f:
                # Write header for P[n][m] values
                f.write("P[n][m] values:\n\n")
                header = "         " + "   ".join([f"P[][{m}]   " for m in range(6)]) + "\n"
                f.write(header)

                # Read all text lines from result_text widget
                text = self.result_text.get("1.0", tk.END)
                for n in range(6):
                    row = f"P[{n}][ ]  "
                    for m in range(6):
                        # Extract each P[n][m] value line from text widget content
                        value_line = [line for line in text.splitlines() if f"P[{n}][{m}]" in line]
                        if value_line:
                            value = value_line[0].split("=")[-1].strip()
                            row += f"{value:<9}   "
                        else:
                            row += "N/A      " + "   "
                    f.write(row.rstrip() + "\n")

                # Write P_rad values header and extract values
                f.write("\nP_rad values:\n\n")
                f.write("                         " + "  ".join([f"P_rad[{n}]" for n in range(6)]) + "\n")
                pr_lines = self.result_text2.get("1.0", tk.END).splitlines()
                pr_values = [line.split("=")[-1].strip() for line in pr_lines if line.startswith("P_rad")]
                f.write("          " + "  ".join([f"{val:<8}" for val in pr_values]) + "\n\n")

                # Write P_ang values header and extract values
                f.write("P_ang values:\n\n")
                f.write("                         " + "  ".join([f"P_ang[{m}]" for m in range(6)]) + "\n")
                pa_values = [line.split("=")[-1].strip() for line in pr_lines if line.startswith("P_ang")]
                f.write("          " + "  ".join([f"{val:<8}" for val in pa_values]) + "\n")

            # Show success message on save
            messagebox.showinfo("Saved", f"Results saved to:\n{file_path}")
        except Exception as e:
            # Show error message on failure
            messagebox.showerror("Error", f"Failed to save file:\n{e}")

    def find_min_radius(self, array, centroid):
        # Find indices of all non-zero pixels in the array
        non_zero_indices = np.argwhere(array != 0)
        # Compute Euclidean distances from centroid to all non-zero pixels
        distances = np.linalg.norm(non_zero_indices - centroid, axis=1)
        # Return the maximum distance (furthest non-zero pixel from centroid)
        return np.max(distances)

    def calculate_min_radius(self):
        if self.array1 is None:
            messagebox.showerror("Error", "No image loaded!")
            return

        Tbg = self.Tbg.get()        # Background temperature to subtract
        RmaxCC = self.RmaxCC.get()  # Maximum radius for padding
        finaly, finalx = self.array1.shape

        # Pad image with zeros to avoid edge effects
        padded_array = np.pad(self.array1, ((RmaxCC, RmaxCC), (RmaxCC, RmaxCC)), mode='constant', constant_values=0)
        # Subtract background and clip negatives to zero
        array2 = np.maximum(0, padded_array - Tbg)

        if array2.size != finalx * finaly:
            messagebox.showerror(
                "Error",
                "Image size mismatch after processing.\nPlease unload and reload image."
            )
            return

        # Reshape back to original image shape
        array3 = np.reshape(array2, (finaly, finalx))

        # Apply circular mask if selected
        if self.use_mask.get():
            mask_r = self.mask_radius.get()
            array3 = self.apply_circular_mask(array3, finalx // 2, finaly // 2, mask_r)

        Tempsum = array3.sum()
        if Tempsum == 0:
            messagebox.showerror("Error", "Sum of temperatures is zero, cannot compute centroid")
            return

        # Calculate intensity-weighted centroid X and Y coordinates
        indices = np.indices(array3.shape)
        Xcc = (indices[1] * array3).sum() / Tempsum
        Ycc = (indices[0] * array3).sum() / Tempsum

        # Find minimum radius (max distance from centroid to non-zero pixel)
        min_radius = self.find_min_radius(array3, np.array([Ycc, Xcc]))
        # Store the ceiling of min_radius in min_radius_value (rounded up)
        self.min_radius_value.set(f"{np.ceil(min_radius):.2f}")

    def calculate_classic_multipoles(self):
        if self.array1 is None:
            messagebox.showerror("Error", "No image loaded!")
            return

        try:
            Tbg = self.Tbg.get()
            RmaxCC = int(self.RmaxCC.get())
            if RmaxCC <= 0:
                raise ValueError("Maximum Radius must be positive.")
        except ValueError as e:
            messagebox.showerror("Error", f"Invalid input: {e}")
            return

        # Background subtraction and clipping negatives
        array2 = np.maximum(0, self.array1 - Tbg)
        finaly, finalx = array2.shape

        # Apply circular mask if enabled
        if self.use_mask.get():
            mask_r = self.mask_radius.get()
            array2 = self.apply_circular_mask(array2, finalx // 2, finaly // 2, mask_r)

        # Remove sources if enabled, replacing rectangular regions with Gaussian noise
        if self.remove_sources_mode.get() and hasattr(self, 'selected_sources'):
            for (x, y, w, h) in self.selected_sources:
                # Clamp coordinates to image boundaries
                x1, x2 = max(0, x), min(finalx, x + w)
                y1, y2 = max(0, y), min(finaly, y + h)

                outside_mask = np.ones(array2.shape, dtype=bool)
                outside_mask[y1:y2, x1:x2] = False
                mean = np.mean(array2[outside_mask])
                std = np.std(array2[outside_mask])

                # Fill masked region with normal-distributed noise
                array2[y1:y2, x1:x2] = np.random.normal(loc=mean, scale=std, size=(y2 - y1, x2 - x1))

        # Pad image to avoid edge effects
        padded_array = np.pad(array2, ((RmaxCC, RmaxCC), (RmaxCC, RmaxCC)), mode='constant', constant_values=0)
        finaly, finalx = padded_array.shape
        array3 = np.reshape(padded_array, (finaly, finalx))

        Tempsum = array3.sum()
        if Tempsum == 0:
            messagebox.showerror("Error", "Sum of temperatures is zero. Please enter a valid radius or adjust background.")
            return

        # Calculate intensity-weighted centroid
        indices = np.indices(array3.shape)
        Xcc = (indices[1] * array3).sum() / Tempsum
        Ycc = (indices[0] * array3).sum() / Tempsum

        # Prepare arrays to hold values for multipole calculations
        array4, array5, array6 = [], [], []
        Xc1 = int(round(Xcc))
        Yc1 = int(round(Ycc))

        for Y in range(Yc1 - RmaxCC, Yc1 + RmaxCC + 1):
            for X in range(Xc1 - RmaxCC, Xc1 + RmaxCC + 1):
                if 0 <= X < finalx and 0 <= Y < finaly:
                    Sigma = array3[Y][X]
                    array4.append(Sigma)
                    R = math.sqrt(((X - Xcc) ** 2) + ((Y - Ycc) ** 2)) * (math.exp(1) / RmaxCC)
                    array5.append(R if R <= math.exp(1) else 0)
                    Phi = math.atan2((Ycc - Y), (X - Xcc))
                    array6.append(Phi if Phi >= 0 else Phi + 2 * math.pi)

        size = 2 * RmaxCC + 1
        if len(array4) != size * size:
            messagebox.showerror("Error", "Data size mismatch for reshaping.")
            return

        # Reshape arrays into 2D images
        array7 = np.reshape(array4, (size, size))
        array8 = np.reshape(array5, (size, size))
        array9 = np.reshape(array6, (size, size))

        # Calculate multipole moments and power ratios
        def moments(s):
            a0 = a1 = a2 = a3 = b1 = b2 = b3 = 0
            for i in range(len(array8)):
                for j in range(len(array8)):
                    modsigma = array7[i][j] + s[i][j]
                    newsig = 0 if modsigma == s[i][j] else modsigma
                    a0 += newsig
                    a1 += newsig * array8[i][j] * math.cos(array9[i][j])
                    b1 += newsig * array8[i][j] * math.sin(array9[i][j])
                    a2 += newsig * array8[i][j] ** 2 * math.cos(2 * array9[i][j])
                    b2 += newsig * array8[i][j] ** 2 * math.sin(2 * array9[i][j])
                    a3 += newsig * array8[i][j] ** 3 * math.cos(3 * array9[i][j])
                    b3 += newsig * array8[i][j] ** 3 * math.sin(3 * array9[i][j])

            aolnR = a0 * math.log(math.e)
            P0 = aolnR ** 2
            P1 = (a1 ** 2 + b1 ** 2) / (2 * math.exp(2))
            P2 = (a2 ** 2 + b2 ** 2) / (2 * 4 * math.exp(4))
            P3 = (a3 ** 2 + b3 ** 2) / (2 * 9 * math.exp(6))
            return a0, a1, a2, a3, b1, b2, b3, P0, P1, P2, P3, P2 / P0, P3 / P0

        # Calculate moments on original data (no added noise)
        a0, a1, a2, a3, b1, b2, b3, P0, P1, P2, P3, P2P0, P3P0 = moments(array7)

        # Display results nicely formatted in result_text3 widget
        self.result_text3.delete(1.0, tk.END)
        width = 50
        self.result_text3.insert(tk.END, (
            f"{f'Centroid: ({Xcc:.2f}, {Ycc:.2f})':^{width}}\n\n"
            f"{f'a₀: {a0:.4e}':^{width}}\n"
            f"{f'a₁: {a1:.4e}':<}{f'b₁: {b1:.4e}':>{width - len(f'a₁: {a1:.4e}')}}\n"
            f"{f'a₂: {a2:.4e}':<}{f'b₂: {b2:.4e}':>{width - len(f'a₂: {a2:.4e}')}}\n"
            f"{f'a₃: {a3:.4e}':<}{f'b₃: {b3:.4e}':>{width - len(f'a₃: {a3:.4e}')}}\n\n"
            f"{f'P₁/P₀ (10⁻⁷): {P1/P0*1E7:.4e}':^{width}}\n"
            f"{f'P₂/P₀ (10⁻⁷): {P2P0*1E7:.4e}':^{width}}\n"
            f"{f'P₃/P₀ (10⁻⁷): {P3P0*1E7:.4e}':^{width}}\n"
        ))

        # Store processed results and plot final classic image
        self.classic_processed_image = array3.copy()
        self.classic_centroid = (Xcc, Ycc)
        self.classic_radius = RmaxCC
        self.plot_classic_image()

    def estimate_classic_errors(self):
        # Check if required data is available for error estimation
        if not hasattr(self, 'classic_processed_image') or not hasattr(self, 'classic_centroid') or not hasattr(self, 'classic_radius'):
            messagebox.showerror("Error", "Run classic multipole calculation first.")
            return

        try:
            mu = float(self.mu_error.get())
            sigma = float(self.std_error.get())
            if sigma <= 0:
                raise ValueError
        except Exception:
            messagebox.showerror("Error", "Please enter valid μ and σ values.")
            return

        # Start the stopwatch for error calculation
        self.error_start_time = time.time()
        self.update_error_stopwatch()

        array3 = self.classic_processed_image
        RmaxCC = self.classic_radius
        Xcc, Ycc = self.classic_centroid
        finaly, finalx = array3.shape

        # Prepare arrays for multipole moments calculation
        array4, array5, array6 = [], [], []
        Xc1 = int(round(Xcc))
        Yc1 = int(round(Ycc))

        for Y in range(Yc1 - RmaxCC, Yc1 + RmaxCC + 1):
            for X in range(Xc1 - RmaxCC, Xc1 + RmaxCC + 1):
                if 0 <= X < finalx and 0 <= Y < finaly:
                    Sigma = array3[Y][X]
                    array4.append(Sigma)
                    R = math.sqrt(((X - Xcc) ** 2) + ((Y - Ycc) ** 2)) * (math.exp(1) / RmaxCC)
                    array5.append(R if R <= math.exp(1) else 0)
                    Phi = math.atan2((Ycc - Y), (X - Xcc))
                    array6.append(Phi if Phi >= 0 else Phi + 2 * math.pi)

        size = 2 * RmaxCC + 1
        if len(array4) != size * size:
            messagebox.showerror("Error", "Data size mismatch for reshaping.")
            return

        array7 = np.reshape(array4, (size, size))
        array8 = np.reshape(array5, (size, size))
        array9 = np.reshape(array6, (size, size))

        # Calculate multipole power ratios with added noise s
        def moments(s):
            a0 = a1 = a2 = a3 = b1 = b2 = b3 = 0
            for i in range(len(array8)):
                for j in range(len(array8)):
                    modsigma = array7[i][j] + s[i][j]
                    newsig = 0 if modsigma == s[i][j] else modsigma
                    a0 += newsig
                    a1 += newsig * array8[i][j] * math.cos(array9[i][j])
                    b1 += newsig * array8[i][j] * math.sin(array9[i][j])
                    a2 += newsig * array8[i][j] ** 2 * math.cos(2 * array9[i][j])
                    b2 += newsig * array8[i][j] ** 2 * math.sin(2 * array9[i][j])
                    a3 += newsig * array8[i][j] ** 3 * math.cos(3 * array9[i][j])
                    b3 += newsig * array8[i][j] ** 3 * math.sin(3 * array9[i][j])
            aolnR = a0 * math.log(math.e)
            P0 = aolnR ** 2
            P2 = (a2 ** 2 + b2 ** 2) / (2 * 4 * math.exp(4))
            P3 = (a3 ** 2 + b3 ** 2) / (2 * 9 * math.exp(6))
            return P2 / P0, P3 / P0

        # Perform Monte Carlo simulation for error estimation
        P2P0_vals, P3P0_vals = [], []
        for _ in range(100):
            # Check if user requested abort
            if self.abort_error_calc.is_set():
                self.error_start_time = None
                self.error_stopwatch_label.config(text="Elapsed Time: 00:00:00.00")
                return
            noise = np.random.normal(loc=mu, scale=sigma, size=array7.shape)
            P2, P3 = moments(noise)
            P2P0_vals.append(P2)
            P3P0_vals.append(P3)

        # Compute standard deviation of results as error estimate
        P2P0_std = np.std(P2P0_vals)
        P3P0_std = np.std(P3P0_vals)

        # Display error estimates in monte_carlo_text widget
        self.monte_carlo_text.delete(1.0, tk.END)
        self.monte_carlo_text.insert(tk.END,
            f"P₂/P₀ Error: ± {P2P0_std * 1e7:.4e}\n"
            f"P₃/P₀ Error: ± {P3P0_std * 1e7:.4e}\n")

        # Stop stopwatch and display final elapsed time
        if self.error_start_time is not None:
            elapsed = time.time() - self.error_start_time
            h = int(elapsed // 3600)
            m = int((elapsed % 3600) // 60)
            s = elapsed % 60
            self.error_stopwatch_label.config(text=f"Final Elapsed Time: {h:02}:{m:02}:{s:05.2f}")
            self.error_start_time = None

    def abort_error_calculation(self):
        self.abort_error_calc.set()  # Signal abort flag
        self.error_stopwatch_label.config(text="Elapsed Time: 00:00:00.00")
        self.monte_carlo_text.insert(tk.END, "\nError calculation aborted.\n")

    def run_error_estimation_thread(self):
        self.abort_error_calc.clear()  # Clear any previous abort flag
        mean = self.mu_error.get()
        std = self.std_error.get()

        # If both mean and std are zero, warn user and don't run estimation
        if mean == 0.0 and std == 0.0:
            messagebox.showwarning("Input Required", "Mean and Std Dev must be non-zero to estimate errors.")
            return

        # Start stopwatch and run error estimation in a separate thread
        self.error_start_time = time.time()
        self.update_error_stopwatch()
        threading.Thread(target=self.estimate_classic_errors, daemon=True).start()
        
    def update_error_stopwatch(self):
        if self.error_start_time is None:
            return  # Stopwatch not running

        elapsed = time.time() - self.error_start_time
        h = int(elapsed // 3600)
        m = int((elapsed % 3600) // 60)
        s = elapsed % 60
        self.error_stopwatch_label.config(text=f"Elapsed Time: {h:02}:{m:02}:{s:05.2f}")
        # Update stopwatch every 100 ms
        self.master.after(100, self.update_error_stopwatch)           

    def plot_classic_image(self):
        Xcc, Ycc = self.classic_centroid
        RmaxCC = self.classic_radius

        # Destroy previous canvas if it exists
        if hasattr(self, 'canvas3') and self.canvas3:
            self.canvas3.get_tk_widget().destroy()

        fig3, ax3 = plt.subplots(figsize=(5, 5))
        image3 = np.copy(self.classic_processed_image)

        scale = self.display_scale.get()
        # Apply display scaling transformation if needed
        if scale == 'log':
            max3 = np.max(image3)
            image3 = np.log1p(image3 / max3 * 10) if max3 > 0 else image3
        elif scale == 'sqrt':
            image3 = np.sqrt(image3)
        elif scale == 'squared':
            image3 = np.square(image3)

        # Normalize image to [0,1] range to improve display
        image3 = (image3 - np.min(image3)) / (np.max(image3) - np.min(image3) + 1e-8)

        # Invert grayscale if requested
        if self.invert_display.get():
            image3 = 1 - image3

        # Display image with colormap from GUI option
        ax3.imshow(image3, cmap=self.colormap.get(), origin='lower', vmin=0, vmax=1)
        # Draw a cyan circle representing the analysis radius
        ax3.add_patch(plt.Circle((Xcc, Ycc), RmaxCC, color='cyan', fill=False))
        # Mark centroid with a magenta circle
        ax3.plot(Xcc, Ycc, marker='o', color='magenta', markersize=8)
        ax3.set_title("Final Image (Power Ratio Method)")

        # Attach matplotlib figure to tkinter canvas and place in grid
        self.canvas3 = FigureCanvasTkAgg(fig3, master=self.master)
        self.canvas3.draw()
        self.canvas3.get_tk_widget().grid(row=13, column=6, rowspan=14, columnspan=4, padx=10, pady=5)

        plt.close(fig3)  # Close matplotlib figure to free memory

if __name__ == "__main__":
    root = tk.Tk()
    app = CenteredMomentGUI(root)
    root.mainloop()
