import torch
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
import threading
from modules.breed_resnet_classifier import BreedClassifierResnet101
from modules.breed_vgg_classifier import BreedClassifierVGG19
from modules.breed_googlenet_classifier import BreedClassifierGoogleNet

def predict_breed(image_path, model_name='resnet'):
    """
    Predict dog breed from image using specified model.

    Args:
        image_path (str): Path to the image file.
        model_name (str): Model to use ('resnet', 'vgg', or 'googlenet').

    Returns:
        str: Predicted breed name.
    """
    model_path = './models/'
    if model_name.lower() == 'resnet':
        model = BreedClassifierResnet101()
        model_path += 'breed_resnet.pth'
    elif model_name.lower() == 'vgg':
        model = BreedClassifierVGG19()
        model_path += 'breed_vgg.pth'
    elif model_name.lower() == 'googlenet':
        model = BreedClassifierGoogleNet()
        model_path += 'breed_googlenet.pth'
    else:
        raise ValueError("Invalid model_name. Choose 'resnet', 'vgg', or 'googlenet'.")

    model.load_model(model_path)
    model.load_out_label_dict('./models/dog_breed_dict.pkl')

    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        raise ValueError(f"Error loading image: {e}")

    prepared_image = model.prepare_image(image).unsqueeze(0)

    with torch.no_grad():
        prediction = model(prepared_image)
        breed = model.get_breed_label(prediction.item())

    return breed


class ModernButton(tk.Canvas):
    """Custom modern button with hover effects"""
    def __init__(self, parent, text, command, bg_color, hover_color, text_color='white', width=200, height=45, **kwargs):
        super().__init__(parent, width=width, height=height, bg=parent['bg'], highlightthickness=0, **kwargs)
        self.command = command
        self.bg_color = bg_color
        self.hover_color = hover_color
        self.text_color = text_color
        self.text = text
        self.width = width
        self.height = height
        self.is_disabled = False
        
        self.draw_button(bg_color)
        self.bind('<Button-1>', self.on_click)
        self.bind('<Enter>', self.on_hover)
        self.bind('<Leave>', self.on_leave)
        
    def draw_button(self, color):
        self.delete('all')
        self.create_rounded_rect(2, 2, self.width-2, self.height-2, radius=8, fill=color, outline='')
        self.create_text(self.width/2, self.height/2, text=self.text, fill=self.text_color, 
                        font=('Segoe UI', 11, 'bold'))
    
    def create_rounded_rect(self, x1, y1, x2, y2, radius=25, **kwargs):
        points = [x1+radius, y1, x1+radius, y1, x2-radius, y1, x2-radius, y1, x2, y1,
                  x2, y1+radius, x2, y1+radius, x2, y2-radius, x2, y2-radius, x2, y2,
                  x2-radius, y2, x2-radius, y2, x1+radius, y2, x1+radius, y2, x1, y2,
                  x1, y2-radius, x1, y2-radius, x1, y1+radius, x1, y1+radius, x1, y1]
        return self.create_polygon(points, smooth=True, **kwargs)
    
    def on_hover(self, event):
        if not self.is_disabled:
            self.draw_button(self.hover_color)
            self.config(cursor='hand2')
    
    def on_leave(self, event):
        if not self.is_disabled:
            self.draw_button(self.bg_color)
            self.config(cursor='')
    
    def on_click(self, event):
        if not self.is_disabled and self.command:
            self.command()
    
    def set_state(self, state):
        self.is_disabled = (state == 'disabled')
        if self.is_disabled:
            self.draw_button('#CCCCCC')
            self.config(cursor='')
        else:
            self.draw_button(self.bg_color)
    
    def set_text(self, text):
        self.text = text
        self.draw_button(self.bg_color if not self.is_disabled else '#CCCCCC')


class DogBreedPredictorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Dog Breed Predictor - AI Classification")
        self.root.geometry("1000x650")
        self.root.minsize(900, 600)
        self.root.configure(bg='#F5F7FA')
        
        # Color scheme
        self.colors = {
            'primary': '#4A90E2',
            'primary_dark': '#357ABD',
            'success': '#5CB85C',
            'success_dark': '#4A9D4A',
            'danger': '#E74C3C',
            'bg_main': '#F5F7FA',
            'bg_card': '#FFFFFF',
            'text_primary': '#2C3E50',
            'text_secondary': '#7F8C8D',
            'border': '#E1E8ED'
        }
        
        self.image_path = tk.StringVar()
        self.model_choice = tk.StringVar(value='resnet')
        self.current_photo = None
        
        # Model descriptions
        self.model_info = {
            'resnet': 'ResNet-101: Deep residual network with 101 layers, excellent accuracy',
            'vgg': 'VGG-19: 19-layer network, robust feature extraction',
            'googlenet': 'GoogLeNet: Efficient inception architecture, fast inference'
        }
        
        self.create_widgets()
        self.center_window()
    
    def center_window(self):
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f'{width}x{height}+{x}+{y}')
    
    def create_widgets(self):
        # Header
        header = tk.Frame(self.root, bg=self.colors['primary'], height=80)
        header.pack(fill=tk.X, side=tk.TOP)
        header.pack_propagate(False)
        
        header_label = tk.Label(header, text="🐕 Dog Breed Predictor", 
                               font=('Segoe UI', 24, 'bold'), 
                               bg=self.colors['primary'], fg='white')
        header_label.pack(pady=20)
        
        subtitle = tk.Label(header, text="AI-Powered Breed Classification System", 
                           font=('Segoe UI', 10), 
                           bg=self.colors['primary'], fg='#E8F4FD')
        subtitle.pack()
        
        # Main container with fixed structure
        main_container = tk.Frame(self.root, bg=self.colors['bg_main'])
        main_container.pack(fill=tk.BOTH, expand=True, padx=30, pady=20)
        
        # Configure grid to prevent deformation
        main_container.grid_rowconfigure(0, weight=1)
        main_container.grid_columnconfigure(0, weight=0, minsize=400)
        main_container.grid_columnconfigure(1, weight=1, minsize=500)
        
        # Left panel - Controls (fixed width)
        left_panel = tk.Frame(main_container, bg=self.colors['bg_card'], 
                             relief=tk.FLAT, bd=0)
        left_panel.grid(row=0, column=0, sticky='nsew', padx=(0, 15))
        
        # Add shadow effect
        self.add_card_style(left_panel)
        
        # Left panel content with padding
        left_content = tk.Frame(left_panel, bg=self.colors['bg_card'])
        left_content.pack(fill=tk.BOTH, expand=True, padx=25, pady=25)
        
        # File selection section
        file_section = tk.LabelFrame(left_content, text="  Image Selection  ", 
                                     font=('Segoe UI', 10, 'bold'),
                                     bg=self.colors['bg_card'], 
                                     fg=self.colors['text_primary'],
                                     relief=tk.FLAT)
        file_section.pack(fill=tk.X, pady=(0, 12))
        
        file_inner = tk.Frame(file_section, bg=self.colors['bg_card'])
        file_inner.pack(fill=tk.X, padx=12, pady=10)
        
        self.path_entry = tk.Entry(file_inner, textvariable=self.image_path, 
                                   font=('Segoe UI', 9), bg='#F8F9FA',
                                   relief=tk.FLAT, bd=0)
        self.path_entry.pack(fill=tk.X, ipady=6, pady=(0, 8))
        
        self.browse_btn = ModernButton(file_inner, "📁  Browse Image", 
                                       self.browse_image,
                                       self.colors['primary'], 
                                       self.colors['primary_dark'],
                                       width=320, height=36)
        self.browse_btn.pack()
        
        # Model selection section
        model_section = tk.LabelFrame(left_content, text="  Model Selection  ", 
                                      font=('Segoe UI', 10, 'bold'),
                                      bg=self.colors['bg_card'], 
                                      fg=self.colors['text_primary'],
                                      relief=tk.FLAT)
        model_section.pack(fill=tk.X, pady=(0, 12))
        
        model_inner = tk.Frame(model_section, bg=self.colors['bg_card'])
        model_inner.pack(fill=tk.X, padx=12, pady=10)
        
        # Style for combobox
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('Custom.TCombobox', 
                       fieldbackground='#F8F9FA',
                       background='white',
                       borderwidth=0,
                       relief=tk.FLAT)
        
        self.model_combo = ttk.Combobox(model_inner, textvariable=self.model_choice, 
                                       values=['resnet', 'vgg', 'googlenet'], 
                                       state='readonly', 
                                       font=('Segoe UI', 9),
                                       style='Custom.TCombobox')
        self.model_combo.pack(fill=tk.X, ipady=6, pady=(0, 8))
        self.model_combo.bind('<<ComboboxSelected>>', self.update_model_info)
        
        # Model info label with fixed height
        self.model_info_label = tk.Label(model_inner, 
                                         text=self.model_info['resnet'],
                                         font=('Segoe UI', 8), 
                                         bg=self.colors['bg_card'],
                                         fg=self.colors['text_secondary'],
                                         wraplength=300,
                                         justify=tk.LEFT,
                                         height=2)
        self.model_info_label.pack(fill=tk.X)
        
        # Predict button
        predict_frame = tk.Frame(left_content, bg=self.colors['bg_card'])
        predict_frame.pack(pady=12)
        
        self.predict_btn = ModernButton(predict_frame, "🔍  Analyze Breed", 
                                       self.predict,
                                       self.colors['success'], 
                                       self.colors['success_dark'],
                                       width=320, height=42)
        self.predict_btn.pack()
        
        # Progress bar (hidden by default)
        self.progress_frame = tk.Frame(left_content, bg=self.colors['bg_card'])
        
        self.progress = ttk.Progressbar(self.progress_frame, 
                                       orient="horizontal", 
                                       length=320, 
                                       mode="indeterminate")
        self.progress.pack()
        
        # Result section with fixed height
        result_section = tk.LabelFrame(left_content, text="  Prediction Result  ", 
                                      font=('Segoe UI', 10, 'bold'),
                                      bg=self.colors['bg_card'], 
                                      fg=self.colors['text_primary'],
                                      relief=tk.FLAT,
                                      height=100)
        result_section.pack(fill=tk.X, pady=(12, 0))
        result_section.pack_propagate(False)
        
        result_inner = tk.Frame(result_section, bg=self.colors['bg_card'])
        result_inner.pack(fill=tk.BOTH, expand=True, padx=12, pady=10)
        
        self.result_label = tk.Label(result_inner, 
                                     text="Select an image and model to begin",
                                     font=('Segoe UI', 10), 
                                     bg=self.colors['bg_card'],
                                     fg=self.colors['text_secondary'],
                                     wraplength=300,
                                     justify=tk.CENTER)
        self.result_label.pack(expand=True)
        
        # Right panel - Image preview (expandable)
        right_panel = tk.Frame(main_container, bg=self.colors['bg_card'], 
                              relief=tk.FLAT, bd=0)
        right_panel.grid(row=0, column=1, sticky='nsew')
        
        self.add_card_style(right_panel)
        
        # Fixed size container for image
        self.image_container = tk.Frame(right_panel, bg=self.colors['bg_card'])
        self.image_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Image canvas with fixed aspect ratio
        self.image_canvas = tk.Canvas(self.image_container, 
                                     bg='#FAFBFC',
                                     highlightthickness=1,
                                     highlightbackground=self.colors['border'])
        self.image_canvas.pack(fill=tk.BOTH, expand=True)
        
        # Placeholder text
        self.placeholder_text = self.image_canvas.create_text(
            250, 250,
            text="📷\n\nNo image selected\n\nClick 'Browse Image' to get started",
            font=('Segoe UI', 14),
            fill=self.colors['text_secondary'],
            justify=tk.CENTER
        )
        
        # Bind resize event
        self.image_canvas.bind('<Configure>', self.on_canvas_resize)
    
    def add_card_style(self, widget):
        """Add modern card shadow effect"""
        widget.config(highlightthickness=1, highlightbackground='#E1E8ED')
    
    def update_model_info(self, event=None):
        model = self.model_choice.get()
        self.model_info_label.config(text=self.model_info.get(model, ''))
    
    def browse_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Dog Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.gif"),
                ("All files", "*.*")
            ]
        )
        if file_path:
            self.image_path.set(file_path)
            self.display_image_preview(file_path)
            self.result_label.config(
                text="Image loaded successfully! Ready to predict.",
                fg=self.colors['text_primary']
            )
    
    def display_image_preview(self, image_path):
        try:
            image = Image.open(image_path).convert('RGB')
            self.current_image = image
            self.update_image_display()
            
        except Exception as e:
            self.image_canvas.delete('all')
            self.image_canvas.create_text(
                self.image_canvas.winfo_width()//2,
                self.image_canvas.winfo_height()//2,
                text=f"❌\n\nError loading image\n{str(e)}",
                font=('Segoe UI', 11),
                fill=self.colors['danger'],
                justify=tk.CENTER
            )
    
    def on_canvas_resize(self, event):
        if hasattr(self, 'current_image'):
            self.update_image_display()
    
    def update_image_display(self):
        if not hasattr(self, 'current_image'):
            return
        
        canvas_width = self.image_canvas.winfo_width()
        canvas_height = self.image_canvas.winfo_height()
        
        if canvas_width <= 1 or canvas_height <= 1:
            return
        
        # Calculate scaling to fit canvas while maintaining aspect ratio
        img_copy = self.current_image.copy()
        img_width, img_height = img_copy.size
        
        scale = min(canvas_width / img_width, canvas_height / img_height) * 0.9
        new_width = int(img_width * scale)
        new_height = int(img_height * scale)
        
        img_resized = img_copy.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        self.current_photo = ImageTk.PhotoImage(img_resized)
        
        self.image_canvas.delete('all')
        
        x = canvas_width // 2
        y = canvas_height // 2
        
        self.image_canvas.create_image(x, y, image=self.current_photo, anchor=tk.CENTER)
    
    def predict(self):
        image_path = self.image_path.get()
        model_name = self.model_choice.get()
        
        if not image_path:
            messagebox.showwarning("No Image", "Please select an image first.")
            return
        
        # Update UI for prediction
        self.predict_btn.set_state('disabled')
        self.predict_btn.set_text("⏳  Analyzing...")
        self.browse_btn.set_state('disabled')
        
        self.progress_frame.pack(pady=10)
        self.progress.start(10)
        
        self.result_label.config(
            text="🔄 Processing image...\nThis may take a few moments",
            fg=self.colors['primary']
        )
        
        # Run prediction in separate thread
        thread = threading.Thread(target=self.run_prediction, args=(image_path, model_name))
        thread.daemon = True
        thread.start()
    
    def run_prediction(self, image_path, model_name):
        try:
            predicted_breed = predict_breed(image_path, model_name)
            self.root.after(0, self.update_result, predicted_breed, True)
        except Exception as e:
            self.root.after(0, self.update_result, str(e), False)
    
    def update_result(self, text, success):
        self.progress.stop()
        self.progress_frame.pack_forget()
        
        self.predict_btn.set_state('normal')
        self.predict_btn.set_text("🔍  Analyze Breed")
        self.browse_btn.set_state('normal')
        
        if success:
            # Format breed name nicely
            breed_name = text.replace('_', ' ').title()
            self.result_label.config(
                text=f"✅ Predicted Breed:\n\n{breed_name}",
                fg=self.colors['success'],
                font=('Segoe UI', 12, 'bold'),
                wraplength=300
            )
        else:
            self.result_label.config(
                text=f"❌ Prediction Error:\n\n{text}",
                fg=self.colors['danger'],
                font=('Segoe UI', 10),
                wraplength=300
            )


def main():
    root = tk.Tk()
    app = DogBreedPredictorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()