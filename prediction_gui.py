import tkinter as tk
from tkinter import messagebox
import joblib

# Correct paths based on your folder structure
loaded_model = joblib.load("models/best_car_purchase_model.pkl")
loaded_scaler = joblib.load("models/car_purchase_scaler.pkl")

def predict_amount():
    try:
        gender = int(entry_gender.get())
        age = int(entry_age.get())
        salary = float(entry_salary.get())
        debt = float(entry_debt.get())
        networth = float(entry_networth.get())

        new_data = [[gender, age, salary, debt, networth]]
        new_scaled = loaded_scaler.transform(new_data)
        prediction = loaded_model.predict(new_scaled)[0]

        messagebox.showinfo("Prediction", f"Estimated Purchase Amount: ${prediction:,.2f}")

    except ValueError:
        messagebox.showerror("Error", "Please enter valid numeric values.")

# GUI window
window = tk.Tk()
window.title("Car Purchase Prediction")
window.geometry("350x250")

labels = ["Gender (0/1)", "Age", "Annual Salary", "Credit Card Debt", "Net Worth"]
entries = []

for i, text in enumerate(labels):
    tk.Label(window, text=text, font=("Arial", 11)).grid(row=i, column=0, padx=10, pady=5, sticky="w")
    entry = tk.Entry(window, font=("Arial", 11))
    entry.grid(row=i, column=1, padx=10, pady=5)
    entries.append(entry)

entry_gender, entry_age, entry_salary, entry_debt, entry_networth = entries

tk.Button(window, text="Predict", font=("Arial", 12, "bold"), bg="#4CAF50", fg="white",
          command=predict_amount).grid(row=6, column=0, columnspan=2, pady=15)

window.mainloop()
