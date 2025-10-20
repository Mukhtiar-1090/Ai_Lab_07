# 🧠 Lab Week #07 – Exam Scheduling Optimization using Simulated Annealing  
**Course:** Artificial Intelligence  
**Department:** Computer Science, Semester 4 (Fall 2025)  
**Student Name:** Mukhtiar Ahmad  
**Instructor:** Dr. Wajeeha Khalil  

---

## 🎯 Objective
The purpose of this lab is to apply **Simulated Annealing (SA)** — a probabilistic optimization algorithm — to solve the **Exam Scheduling Problem**.  
The goal is to find an efficient timetable that minimizes student exam conflicts, respects room capacities, and satisfies scheduling constraints.

---

## 🧩 Problem Definition
The **Exam Scheduling Problem** assigns multiple exams to available time slots and rooms such that:
- No student has two exams in the same time slot (**hard constraint**).
- Room capacities are not exceeded.
- Students do not have more than two exams per day (**soft constraint**).
- Optional: Exams from the same department should not overlap.

**Scenario:**
- 14 Exams  
- 4 Rooms (with capacity limits)  
- 8 Time Slots (4 days × 2 slots per day)  
- 36 Students, each registered for 3–6 exams  

---

## 🧮 Data Representation
- **Solution Format:**  
  A list of tuples representing `(slot, room)` assignments for each exam.  
  Example:  
means:
- Exam 1 → Slot 1, Room R1  
- Exam 2 → Slot 3, Room R2  
- Exam 3 → Slot 2, Room R3  
- etc.

- **Student Registrations:**  
Randomly generated dataset of 36 students and their selected exams.  

- **Cost Function:**  
Lower cost means a better schedule.

---

## 🔬 Algorithm Design
The **Simulated Annealing (SA)** algorithm gradually improves the schedule by exploring and accepting both better and, occasionally, worse solutions to escape local minima.

**Parameters Used:**
| Parameter | Description | Typical Values |
|------------|--------------|----------------|
| Initial Temperature (T₀) | Starting temperature controlling exploration | 1000–5000 |
| Cooling Rate (α) | Temperature decay factor | 0.90–0.97 |
| Iterations per Temperature | Number of iterations before cooling | 200–400 |
| Stop Temperature | When to stop annealing | 0.5 |
| Neighbor Functions | Modify one or more exams randomly | Swap / Reassign / Mixed |

---

## ⚙️ Implementation Structure
**File:** `sa_exam_scheduler_extended.py`

**Key Modules:**
1. `calculate_cost()` – Computes hard and soft constraint penalties  
2. `neighbor_*()` – Generates neighboring solutions  
3. `simulated_annealing()` – Core optimization algorithm  
4. `schedule_to_table()` – Converts schedule to readable format  
5. `run_experiments_and_save()` – Runs and logs multiple experiments  

**Dependencies:**
- Python 3.x  
- `pandas`  
- `matplotlib`  

Install dependencies:
```bash
pip install pandas matplotlib
