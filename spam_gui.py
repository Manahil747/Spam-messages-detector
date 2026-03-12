import tkinter as tk
from tkinter import messagebox
import joblib
import string
import matplotlib.pyplot as plt

# Load trained model and vectorizer
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Track counts
spam_count = 0
ham_count = 0

# Text cleaning function
def clean_text(text):
    text = text.lower()
    return ''.join([c for c in text if c not in string.punctuation])

# Spam checking function
def check_spam():
    global spam_count, ham_count

    msg = entry.get()
    if not msg.strip():
        messagebox.showwarning("Input Error", "Please enter a message.")
        return

    clean_msg = clean_text(msg)
    vec = vectorizer.transform([clean_msg])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0][1]

    # Show result
    if prob > 0.75:
        result = f"This message is likely SPAM.\nConfidence: {round(prob*100, 2)}%"
        spam_count += 1
    elif prob < 0.30:
        result = f"This message is NOT SPAM.\nConfidence: {round((1-prob)*100, 2)}%"
        ham_count += 1
    else:
        result = f"This message is UNCERTAIN.\nSpam Confidence: {round(prob*100, 2)}%"

    messagebox.showinfo("Result", result)

    with open("result_log.txt", "a", encoding="utf-8") as file:
        file.write(f"Message: {msg}\nPrediction: {pred} | Confidence: {round(prob*100, 2)}%\n\n")
# Clear input
def clear_text():
    entry.delete(0, tk.END)

# Close app
def close_app():
    app.destroy()

# Show accuracy graph
def show_graph():
    labels = ['Spam', 'Ham']
    values = [spam_count, ham_count]

    plt.bar(labels, values, color=['#d32f2f', '#388e3c'])
    plt.title("Spam vs Ham Messages Checked")
    plt.xlabel("Message Type")
    plt.ylabel("Count")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

# ========== GUI ==========

app = tk.Tk()
app.title("Smart Spam Detector")
app.geometry("540x320")
app.resizable(False, False)
app.config(bg="#f2f7ff")

title = tk.Label(app, text="Enter your message below", font=("Arial", 14, "bold"), bg="#f2f7ff")
title.pack(pady=10)

entry = tk.Entry(app, width=60, font=("Arial", 12))
entry.pack(pady=10)

# Buttons
button_frame = tk.Frame(app, bg="#f2f7ff")
button_frame.pack(pady=15)

btn_check = tk.Button(button_frame, text="Check Spam", command=check_spam, bg="#0066cc", fg="white", font=("Arial", 12), width=15)
btn_check.grid(row=0, column=0, padx=5)

btn_clear = tk.Button(button_frame, text="Clear", command=clear_text, bg="#f57c00", fg="white", font=("Arial", 12), width=10)
btn_clear.grid(row=0, column=1, padx=5)

btn_close = tk.Button(button_frame, text="Close", command=close_app, bg="#d32f2f", fg="white", font=("Arial", 12), width=10)
btn_close.grid(row=0, column=2, padx=5)

btn_graph = tk.Button(button_frame, text="Show Graph", command=show_graph, bg="#4caf50", fg="white", font=("Arial", 12), width=12)
btn_graph.grid(row=0, column=3, padx=5)

footer = tk.Label(app, text="Made with 💻 Python & ML", font=("Arial", 10), bg="#f2f7ff", fg="#888")
footer.pack(side="bottom", pady=10)

app.mainloop()

