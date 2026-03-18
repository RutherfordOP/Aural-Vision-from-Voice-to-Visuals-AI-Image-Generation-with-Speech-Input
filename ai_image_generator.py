import tkinter as tk
from tkinter import ttk, scrolledtext, filedialog, messagebox
import tkinter.font as tkFont
from PIL import Image, ImageTk
import os
import io
import base64
from datetime import datetime
import random
import webbrowser
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
import threading
import speech_recognition as sr

# Import functions from example2.py
from example2 import load_finetuned_model, generate_image, get_speech_input

class AIImageGeneratorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AuralVision: From Voice to Visuals")
        self.root.geometry("900x700")
        self.root.minsize(800, 600)
        
        self.dark_mode = False
        self.colors = {
            "primary": "#4e54c8",
            "secondary": "#8f94fb",
            "accent": "#6acde1",
            "bg_light": "#f9f9f9",
            "text_light": "#333333",
            "text_dark": "#f9f9f9"
        }
        
        self.history = []
        self.recognizer = sr.Recognizer()
        self.is_listening = False
        
        # Load the model once at startup
        try:
            self.pipe = load_finetuned_model()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {e}")
            self.pipe = None
            
        self.setup_ui()

    # Keep setup_ui() as is, no changes needed there
    def setup_ui(self):
        # Configure style
        self.style = ttk.Style()
        self.style.configure("TButton", font=("Arial", 10))
        
        # Main frame
        main_frame = tk.Frame(self.root, bg=self.colors["bg_light"])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Header with logo and title
        header_frame = tk.Frame(main_frame, bg=self.colors["accent"])
        header_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Logo and title
        logo_label = tk.Label(header_frame, text="AV", font=("Arial", 24, "bold"), 
                              bg=self.colors["primary"], fg=self.colors["text_dark"],
                              width=2, height=1, borderwidth=0)
        logo_label.pack(side=tk.LEFT, padx=10, pady=10)
        
        title_label = tk.Label(header_frame, text="AuralVision: From Voice to Visuals", 
                              font=("Arial", 18, "bold"), bg=self.colors["accent"],
                              fg=self.colors["text_light"])
        title_label.pack(side=tk.LEFT, padx=10, pady=10)
        
        # Dark mode toggle
        self.dark_mode_btn = tk.Button(header_frame, text="🌙", font=("Arial", 14),
                                       bg=self.colors["bg_light"], fg=self.colors["text_light"],
                                       command=self.toggle_dark_mode, width=3, height=1)
        self.dark_mode_btn.pack(side=tk.RIGHT, padx=10, pady=10)
        
        # Create content frame
        content_frame = tk.Frame(main_frame, bg=self.colors["bg_light"])
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create left sidebar for history
        self.sidebar_frame = tk.Frame(content_frame, bg=self.colors["primary"], width=200)
        self.sidebar_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        # History title
        history_label = tk.Label(self.sidebar_frame, text="History", font=("Arial", 12, "bold"),
                                bg=self.colors["primary"], fg=self.colors["text_dark"])
        history_label.pack(fill=tk.X, padx=10, pady=10)
        
        # History list
        self.history_frame = tk.Frame(self.sidebar_frame, bg=self.colors["primary"])
        self.history_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        
        # Right panel
        right_panel = tk.Frame(content_frame, bg=self.colors["bg_light"])
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Chat/display area
        self.chat_frame = tk.Frame(right_panel, bg=self.colors["bg_light"], bd=1, relief=tk.SUNKEN)
        self.chat_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Welcome message
        welcome_frame = tk.Frame(self.chat_frame, bg=self.colors["bg_light"])
        welcome_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        welcome_title = tk.Label(welcome_frame, text="Welcome to AI Image Generator", 
                                font=("Arial", 16, "bold"), bg=self.colors["bg_light"],
                                fg=self.colors["text_light"])
        welcome_title.pack(pady=(40, 10))
        
        welcome_msg = tk.Label(welcome_frame, text="Enter a description or use the microphone to generate an image", 
                              font=("Arial", 12), bg=self.colors["bg_light"],
                              fg=self.colors["text_light"])
        welcome_msg.pack(pady=(0, 40))
        
        # Create scrollable chat display
        self.chat_display = scrolledtext.ScrolledText(self.chat_frame, wrap=tk.WORD, 
                                                     bg=self.colors["bg_light"], 
                                                     fg=self.colors["text_light"],
                                                     font=("Arial", 10), state=tk.DISABLED)
        self.chat_display.place(relwidth=1, relheight=1)
        
        # Input area
        input_frame = tk.Frame(right_panel, bg=self.colors["bg_light"])
        input_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Image description input
        self.input_var = tk.StringVar()
        input_entry = tk.Entry(input_frame, textvariable=self.input_var, 
                             font=("Arial", 12), bd=1, relief=tk.SOLID)
        input_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        input_entry.bind("<Return>", lambda event: self.generate_image())
        
        # Microphone button
        self.mic_btn = tk.Button(input_frame, text="🎤", bg=self.colors["secondary"],
                               fg=self.colors["text_dark"], font=("Arial", 12, "bold"),
                               width=2, command=self.toggle_speech_recognition)
        self.mic_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        # Generate button
        generate_btn = tk.Button(input_frame, text="🎨 Generate", bg=self.colors["primary"],
                                fg=self.colors["text_dark"], font=("Arial", 10, "bold"),
                                command=self.generate_image)
        generate_btn.pack(side=tk.LEFT, padx=(0, 0))
        
        # Speech status indicator
        self.speech_status = tk.Label(right_panel, text="", font=("Arial", 9, "italic"),
                                    bg=self.colors["bg_light"], fg="gray")
        self.speech_status.pack(fill=tk.X, pady=(0, 5))
        
        # Suggestion chips
        suggestion_frame = tk.Frame(right_panel, bg=self.colors["bg_light"])
        suggestion_frame.pack(fill=tk.X, pady=(0, 10))
        
        suggestions = [
            ("Sunset", "sunset over mountains"),
            ("Space", "space nebula with stars"),
            ("Fantasy", "fantasy castle with dragons")
        ]
        
        for label, prompt in suggestions:
            chip = tk.Button(suggestion_frame, text=label, font=("Arial", 9),
                           bg=self.colors["secondary"], fg=self.colors["text_dark"],
                           bd=0, padx=10, pady=2,
                           command=lambda p=prompt: self.set_suggestion(p))
            chip.pack(side=tk.LEFT, padx=(0, 10))
        
        # Action buttons
        button_frame = tk.Frame(right_panel, bg=self.colors["bg_light"])
        button_frame.pack(fill=tk.X)
        
        clear_btn = tk.Button(button_frame, text="🗑 Clear", bg="#FF4B4B",
                             fg=self.colors["text_dark"], font=("Arial", 10),
                             command=self.clear_chat)
        clear_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        
        save_btn = tk.Button(button_frame, text="💾 Save PDF", bg="#008CBA",
                            fg=self.colors["text_dark"], font=("Arial", 10),
                            command=self.save_as_pdf)
        save_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        
        export_btn = tk.Button(button_frame, text="🖼 Export Image", bg="#FF9800",
                              fg=self.colors["text_dark"], font=("Arial", 10),
                              command=self.export_image)
        export_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        
        share_btn = tk.Button(button_frame, text="📤 Share", bg="#2ecc71",
                             fg=self.colors["text_dark"], font=("Arial", 10),
                             command=self.share_image)
        share_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(5, 0))
        
        # Footer
        footer_frame = tk.Frame(main_frame, bg=self.colors["bg_light"])
        footer_frame.pack(fill=tk.X, pady=(10, 0))
        
        footer_text = tk.Label(footer_frame, text="© 2025 AI Image Generator", 
                              font=("Arial", 8), bg=self.colors["bg_light"],
                              fg=self.colors["text_light"])
        footer_text.pack(side=tk.LEFT)
        
        help_btn = tk.Label(footer_frame, text="Help", font=("Arial", 8, "underline"), 
                           bg=self.colors["bg_light"], fg=self.colors["primary"], cursor="hand2")
        help_btn.pack(side=tk.RIGHT, padx=(0, 10))
        help_btn.bind("<Button-1>", lambda e: self.show_help())
        
        about_btn = tk.Label(footer_frame, text="About", font=("Arial", 8, "underline"), 
                            bg=self.colors["bg_light"], fg=self.colors["primary"], cursor="hand2")
        about_btn.pack(side=tk.RIGHT, padx=(0, 10))
        about_btn.bind("<Button-1>", lambda e: self.show_about())

    def generate_image(self):
        description = self.input_var.get().strip()
        
        if not description:
            messagebox.showinfo("Input Required", "Please enter an image description.")
            return
            
        if not self.pipe:
            messagebox.showerror("Error", "Model not loaded correctly.")
            return
        
        self.chat_display.config(state=tk.NORMAL)
        self.chat_display.delete(1.0, tk.END)
        self.chat_display.insert(tk.END, f"You: {description}\n\n", "user_message")
        self.chat_display.insert(tk.END, "AI: Generating image...\n", "ai_message")
        self.root.update()
        
        # Generate image in a separate thread to keep UI responsive
        threading.Thread(target=self.process_image_generation, args=(description,)).start()
        
        timestamp = datetime.now().strftime("%H:%M:%S")
        history_item = {
            "description": description,
            "timestamp": timestamp
        }
        self.history.append(history_item)
        self.update_history_display()
        
        self.input_var.set("")

    def process_image_generation(self, description):
        try:
            # Use the output_dir from example2.py
            output_dir = r"D:\Users\Rushank\Amrita\Amrita\SEM_6\NNDL\Hackathon\outputs\generated_images"
            sanitized_prompt = "".join(c if c.isalnum() else "_" for c in description[:50])
            output_path = os.path.join(output_dir, f"generated_{sanitized_prompt}.png")
            
            # Generate image using example2.py function
            image = generate_image(self.pipe, description, output_path)
            self.current_image = image
            
            # Convert to PhotoImage for Tkinter
            photo_img = ImageTk.PhotoImage(image)
            
            # Update GUI from thread
            self.root.after(0, lambda: self.display_generated_image(photo_img))
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", f"Image generation failed: {e}"))

    def display_generated_image(self, photo_img):
        self.chat_display.config(state=tk.NORMAL)
        self.chat_display.delete("end-2l", tk.END)  # Remove loading message
        self.chat_display.insert(tk.END, "AI: Image generated successfully!\n\n", "ai_message")
        
        image_label = tk.Label(self.chat_display, image=photo_img)
        image_label.image = photo_img  # Keep reference
        self.chat_display.window_create(tk.END, window=image_label)
        self.chat_display.insert(tk.END, "\n\n")
        self.chat_display.config(state=tk.DISABLED)
        self.chat_display.see(tk.END)

    def toggle_speech_recognition(self):
        if self.is_listening:
            self.is_listening = False
            self.mic_btn.config(bg=self.colors["secondary"], text="🎤")
            self.speech_status.config(text="")
        else:
            self.is_listening = True
            self.mic_btn.config(bg="#ff4444", text="⏹")
            self.speech_status.config(text="Listening... Speak now")
            threading.Thread(target=self.recognize_speech, daemon=True).start()

    def recognize_speech(self):
        try:
            # Use get_speech_input from example2.py
            text = get_speech_input()
            
            if text:
                self.root.after(0, lambda: self.input_var.set(text))
                self.root.after(0, lambda: self.speech_status.config(text=f"Recognized: {text}"))
                self.root.after(500, self.generate_image)
            else:
                self.root.after(0, lambda: self.speech_status.config(text="Speech recognition failed"))
        except Exception as e:
            self.root.after(0, lambda: self.speech_status.config(text=f"Error: {str(e)}"))
        finally:
            self.is_listening = False
            self.root.after(0, lambda: self.mic_btn.config(bg=self.colors["secondary"], text="🎤"))

    def toggle_dark_mode(self):
        # Toggle dark mode
        self.dark_mode = not self.dark_mode
        
        if self.dark_mode:
            # Dark mode colors
            self.colors["bg_light"] = "#1a1a1a"
            self.colors["primary"] = "#2c3e50"
            self.colors["secondary"] = "#34495e"
            self.colors["accent"] = "#3498db"
            self.dark_mode_btn.config(text="☀️")
        else:
            # Light mode colors
            self.colors["bg_light"] = "#f9f9f9"
            self.colors["primary"] = "#4e54c8"
            self.colors["secondary"] = "#8f94fb"
            self.colors["accent"] = "#6acde1"
            self.dark_mode_btn.config(text="🌙")
        
        # Update UI with new colors
        self.update_ui_colors()
    
    def update_ui_colors(self):
        # This method updates all UI elements with the current color scheme
        # In a complete implementation, all widgets would be updated here
        
        # Update main frame
        for widget in self.root.winfo_children():
            if isinstance(widget, tk.Frame):
                widget.config(bg=self.colors["bg_light"])
                
        # Update chat display
        self.chat_display.config(bg=self.colors["bg_light"], fg=self.colors["text_light"])
        
        # Update speech status
        self.speech_status.config(bg=self.colors["bg_light"])
    
    def set_suggestion(self, prompt):
        # Set the input field with a suggestion
        self.input_var.set(prompt)
    '''
    def generate_image(self):
        # Get the image description
        description = self.input_var.get().strip()
        
        if not description:
            messagebox.showinfo("Input Required", "Please enter an image description.")
            return
        
        # Clear the welcome message if it exists
        self.chat_display.config(state=tk.NORMAL)
        self.chat_display.delete(1.0, tk.END)
        
        # Add user prompt to chat
        self.chat_display.insert(tk.END, f"You: {description}\n\n", "user_message")
        
        # Show loading message
        self.chat_display.insert(tk.END, "AI: Generating image...\n", "ai_message")
        self.root.update()
        
        # Generate a placeholder image (in a real app, this would call an AI service)
        self.generate_placeholder_image()
        
        # Add to history
        timestamp = datetime.now().strftime("%H:%M:%S")
        history_item = {
            "description": description,
            "timestamp": timestamp
        }
        self.history.append(history_item)
        self.update_history_display()
        
        # Clear input
        self.input_var.set("")
    '''
    def toggle_speech_recognition(self):
        if self.is_listening:
            # Stop listening
            self.is_listening = False
            self.mic_btn.config(bg=self.colors["secondary"], text="🎤")
            self.speech_status.config(text="")
        else:
            # Start listening
            self.is_listening = True
            self.mic_btn.config(bg="#ff4444", text="⏹")
            self.speech_status.config(text="Listening... Speak now")
            
            # Start speech recognition in a separate thread
            threading.Thread(target=self.recognize_speech, daemon=True).start()
    
    def recognize_speech(self):
        try:
            with sr.Microphone() as source:
                # Adjust for ambient noise
                self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                
                # Update status
                self.root.after(0, lambda: self.speech_status.config(text="Listening... Speak now"))
                
                # Listen for audio
                audio = self.recognizer.listen(source, timeout=5, phrase_time_limit=10)
                
                # Update status
                self.root.after(0, lambda: self.speech_status.config(text="Processing speech..."))
                
                try:
                    # Recognize speech
                    text = self.recognizer.recognize_google(audio)
                    
                    # Update input field with recognized text
                    self.root.after(0, lambda: self.input_var.set(text))
                    self.root.after(0, lambda: self.speech_status.config(text=f"Recognized: {text}"))
                    
                    # Auto-generate if text was recognized
                    if text:
                        self.root.after(500, self.generate_image)
                        
                except sr.UnknownValueError:
                    self.root.after(0, lambda: self.speech_status.config(text="Could not understand audio"))
                except sr.RequestError as e:
                    self.root.after(0, lambda: self.speech_status.config(text=f"Error: {str(e)}"))
                    
        except Exception as e:
            self.root.after(0, lambda: self.speech_status.config(text=f"Error accessing microphone: {str(e)}"))
            
        finally:
            # Reset button state
            self.is_listening = False
            self.root.after(0, lambda: self.mic_btn.config(bg=self.colors["secondary"], text="🎤"))
    
    def generate_placeholder_image(self):
        # Generate a placeholder image (random colored rectangles)
        # In a real app, this would be replaced with actual AI image generation
        
        # Create a new placeholder image
        width, height = 300, 200
        img = Image.new('RGB', (width, height), color=(
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(0, 255)
        ))
        
        # Draw some random shapes
        from PIL import ImageDraw
        draw = ImageDraw.Draw(img)
        
        for _ in range(5):
            shape_color = (
                random.randint(0, 255),
                random.randint(0, 255),
                random.randint(0, 255)
            )
            
            x1 = random.randint(0, width-50)
            y1 = random.randint(0, height-50)
            x2 = x1 + random.randint(50, 100)
            y2 = y1 + random.randint(50, 100)
            
            if x2 > width: x2 = width
            if y2 > height: y2 = height
            
            draw.rectangle((x1, y1, x2, y2), fill=shape_color)
        
        # Convert to PhotoImage for display
        self.current_image = img
        photo_img = ImageTk.PhotoImage(img)
        
        # Display the image
        self.chat_display.config(state=tk.NORMAL)
        self.chat_display.delete("end-2l", tk.END)  # Remove loading message
        self.chat_display.insert(tk.END, "AI: Image generated successfully!\n\n", "ai_message")
        
        # Create a label to display the image
        image_label = tk.Label(self.chat_display, image=photo_img)
        image_label.image = photo_img  # Keep a reference
        
        # Insert the image into the text widget
        self.chat_display.window_create(tk.END, window=image_label)
        self.chat_display.insert(tk.END, "\n\n")
        self.chat_display.config(state=tk.DISABLED)
        self.chat_display.see(tk.END)
    
    def update_history_display(self):
        # Clear existing history widgets
        for widget in self.history_frame.winfo_children():
            widget.destroy()
            
        # Add history items (most recent first)
        for item in reversed(self.history):
            history_item = tk.Frame(self.history_frame, bg=self.colors["secondary"],
                                  padx=5, pady=5, bd=1, relief=tk.RAISED)
            history_item.pack(fill=tk.X, pady=5)
            
            # Add description text (truncated if too long)
            desc = item["description"]
            if len(desc) > 20:
                desc = desc[:17] + "..."
                
            desc_label = tk.Label(history_item, text=desc, 
                                 font=("Arial", 9), bg=self.colors["secondary"],
                                 fg=self.colors["text_dark"])
            desc_label.pack(anchor=tk.W)
            
            # Add timestamp
            time_label = tk.Label(history_item, text=item["timestamp"], 
                                 font=("Arial", 8), bg=self.colors["secondary"],
                                 fg=self.colors["text_dark"])
            time_label.pack(anchor=tk.W)
            
            # Make the whole item clickable
            history_item.bind("<Button-1>", lambda e, d=item["description"]: 
                             self.load_from_history(d))
    
    def load_from_history(self, description):
        # Set the input field with values from history
        self.input_var.set(description)
        
        # Generate the image again
        self.generate_image()
    
    def clear_chat(self):
        # Clear the chat display
        self.chat_display.config(state=tk.NORMAL)
        self.chat_display.delete(1.0, tk.END)
        
        # Add welcome message
        welcome_title = tk.Label(self.chat_display, text="Welcome to AI Image Generator", 
                                font=("Arial", 16, "bold"), bg=self.colors["bg_light"],
                                fg=self.colors["text_light"])
        
        welcome_msg = tk.Label(self.chat_display, text="Enter a description or use the microphone to generate an image", 
                              font=("Arial", 12), bg=self.colors["bg_light"],
                              fg=self.colors["text_light"])
        
        self.chat_display.window_create(tk.END, window=welcome_title)
        self.chat_display.insert(tk.END, "\n\n")
        self.chat_display.window_create(tk.END, window=welcome_msg)
        self.chat_display.config(state=tk.DISABLED)
        
        # Clear history
        self.history = []
        self.update_history_display()
    
    def save_as_pdf(self):
        if not self.history:
            messagebox.showinfo("No Content", "There's nothing to save yet. Generate some images first!")
            return
            
        # Ask for save location
        file_path = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
            title="Save Chat History as PDF"
        )
        
        if not file_path:
            return
            
        # Create PDF
        c = canvas.Canvas(file_path, pagesize=letter)
        width, height = letter
        
        # Add title
        c.setFont("Helvetica-Bold", 16)
        c.drawString(50, height - 50, "AI Image Generator - Chat History")
        
        # Add timestamp
        c.setFont("Helvetica", 10)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        c.drawString(50, height - 70, f"Generated on: {timestamp}")
        
        # Add content from history
        y_position = height - 100
        c.setFont("Helvetica-Bold", 12)
        
        for item in self.history:
            if y_position < 100:  # Start a new page if needed
                c.showPage()
                y_position = height - 50
            
            c.drawString(50, y_position, f"Description: {item['description']}")
            y_position -= 20
            c.drawString(50, y_position, f"Time: {item['timestamp']}")
            y_position -= 40
        
        c.save()
        messagebox.showinfo("Success", f"Chat history saved as PDF to {file_path}")
    
    def export_image(self):
        if not hasattr(self, 'current_image'):
            messagebox.showinfo("No Image", "Generate an image first!")
            return
            
        # Ask for save location
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("All files", "*.*")],
            title="Save Current Image"
        )
        
        if not file_path:
            return
            
        # Save the image
        self.current_image.save(file_path)
        messagebox.showinfo("Success", f"Image saved to {file_path}")
    
    def share_image(self):
        # In a real app, this would implement sharing functionality
        # For this example, we'll just show a message
        messagebox.showinfo("Share", "Sharing functionality would be implemented here.\n\n"
                                  "In a real app, this would allow sharing to social media, "
                                  "email, or generating a shareable link.")
    
    def show_help(self):
        # Create help dialog
        help_dialog = tk.Toplevel(self.root)
        help_dialog.title("Help")
        help_dialog.geometry("400x350")
        help_dialog.resizable(False, False)
        
        help_frame = tk.Frame(help_dialog, bg=self.colors["bg_light"], padx=20, pady=20)
        help_frame.pack(fill=tk.BOTH, expand=True)
        
        tk.Label(help_frame, text="How to Use AI Image Generator", 
                font=("Arial", 14, "bold"), bg=self.colors["bg_light"],
                fg=self.colors["text_light"]).pack(pady=(0, 10))
        
        help_text = """
        1. Type a description of the image you want to generate
           OR
           Click the microphone button and speak your description
        2. Click "Generate" to create your image (or wait after speaking)
        3. Use the buttons below to save, export, or share your creations

        Try using detailed descriptions for better results!
        """
        
        tk.Label(help_frame, text=help_text, justify=tk.LEFT, 
                bg=self.colors["bg_light"], fg=self.colors["text_light"]).pack()
        
        tk.Button(help_frame, text="Close", command=help_dialog.destroy).pack(pady=10)
    
    def show_about(self):
        # Create about dialog
        about_dialog = tk.Toplevel(self.root)
        about_dialog.title("About")
        about_dialog.geometry("400x200")
        about_dialog.resizable(False, False)
        
        about_frame = tk.Frame(about_dialog, bg=self.colors["bg_light"], padx=20, pady=20)
        about_frame.pack(fill=tk.BOTH, expand=True)
        
        tk.Label(about_frame, text="About AI Image Generator", 
                font=("Arial", 14, "bold"), bg=self.colors["bg_light"],
                fg=self.colors["text_light"]).pack(pady=(0, 10))
        
        about_text = """
        This application uses advanced AI to generate images based on text descriptions 
        and voice commands.

        Created by Team_18_hackathon.
        """
        
        tk.Label(about_frame, text=about_text, justify=tk.CENTER, 
                bg=self.colors["bg_light"], fg=self.colors["text_light"]).pack()
        
        tk.Button(about_frame, text="Close", command=about_dialog.destroy).pack(pady=10)

    def load_from_history(self, description):
        self.input_var.set(description)
        self.generate_image()

# Rest of the code (main block) remains the same
if __name__ == "__main__":
    root = tk.Tk()
    app = AIImageGeneratorApp(root)
    root.mainloop()