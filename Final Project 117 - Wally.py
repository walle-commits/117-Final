"""
Wally Moreno Final Project
"""

import json
import os
import re
import sqlite3
import threading
import tkinter as tk
from contextlib import closing
from datetime import datetime
from tkinter import messagebox

from google import genai

MODEL_NAME = "gemini-3.5-flash-lite"
DB_FILE = "vocab_quest.db"
NUM_WORDS = 10
NUM_QUESTIONS = 6  # assignment says at least 5


# ---------------------------------------------------------------- Gemini stuff
def get_client():
    """Make a Gemini client using the API key from the environment."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY isn't set. Set it to your API key and restart."
        )
    return genai.Client(api_key=api_key)


def ask_gemini_json(prompt):
    """Send a prompt to Gemini and return its reply parsed as JSON."""
    client = get_client()
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config={"response_mime_type": "application/json"},
    )
    text = (response.text or "").strip()
    # sometimes the model wraps the JSON in ``` fences anyway
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError as err:
        raise ValueError("Gemini's reply was garbled. Try again.") from err


def generate_vocabulary(language, topic):
    """Get a list of vocab word dictionaries from Gemini for a language/topic."""
    prompt = (
        f"Generate exactly {NUM_WORDS} {language} vocabulary words about "
        f"'{topic}' for a beginner. Respond ONLY with a JSON array. Each item "
        f"is an object with string keys: 'word' (in {language}), 'translation' "
        f"(English), 'sentence' (a simple {language} sentence using the word), "
        "and 'sentence_translation' (that sentence in English)."
    )
    data = ask_gemini_json(prompt)
    keys = ["word", "translation", "sentence", "sentence_translation"]
    if not isinstance(data, list) or not data:
        raise ValueError("Gemini didn't send back a word list. Try again.")

    words = []
    for item in data[:NUM_WORDS]:
        if not isinstance(item, dict) or any(k not in item for k in keys):
            raise ValueError("Some words were missing info. Try again.")
        words.append({k: str(item[k]).strip() for k in keys})
    return words


def generate_quiz(language, words):
    """Get a list of multiple-choice question dictionaries based on the words."""
    word_list = "\n".join(f"- {w['word']} = {w['translation']}" for w in words)
    prompt = (
        f"Make a multiple-choice quiz with exactly {NUM_QUESTIONS} questions on "
        f"these {language} words:\n{word_list}\n\n"
        "Mix it up: translate a word, fill in the blank in a sentence, and "
        "match a word to its meaning. Respond ONLY with a JSON array. Each "
        "item is an object with 'question' (string), 'options' (array of "
        "exactly 4 strings), and 'answer' (must exactly match one option)."
    )
    data = ask_gemini_json(prompt)
    if not isinstance(data, list):
        raise ValueError("Gemini didn't send back a quiz. Try again.")

    questions = []
    for item in data:
        try:
            options = [str(o).strip() for o in item["options"]]
            answer = str(item["answer"]).strip()
            question = str(item["question"]).strip()
        except (KeyError, TypeError):
            continue
        if answer in options:
            questions.append(
                {"question": question, "options": options, "answer": answer}
            )

    if len(questions) < 5:
        raise ValueError("The quiz came back too short. Try again.")
    return questions


def grade_quiz(questions, user_answers):
    """Count how many answers match the right ones and return the score."""
    score = 0
    for question, chosen in zip(questions, user_answers):
        if chosen == question["answer"]:
            score += 1
    return score


# ------------------------------------------------------------------- Database
def init_db():
    """Create the tables if they aren't there yet."""
    with closing(sqlite3.connect(DB_FILE)) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                language TEXT NOT NULL,
                topic TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS words (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL REFERENCES sessions(id),
                word TEXT, translation TEXT,
                sentence TEXT, sentence_translation TEXT
            );
            CREATE TABLE IF NOT EXISTS quiz_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL REFERENCES sessions(id),
                score INTEGER NOT NULL,
                total INTEGER NOT NULL,
                taken_at TEXT NOT NULL
            );
            """
        )
        conn.commit()


def save_session(language, topic, words):
    """Save the language, topic and words, and return the new session id."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    with closing(sqlite3.connect(DB_FILE)) as conn:
        cur = conn.execute(
            "INSERT INTO sessions (language, topic, created_at) VALUES (?, ?, ?)",
            (language, topic, now),
        )
        session_id = cur.lastrowid
        conn.executemany(
            "INSERT INTO words (session_id, word, translation, sentence, "
            "sentence_translation) VALUES (?, ?, ?, ?, ?)",
            [
                (session_id, w["word"], w["translation"], w["sentence"],
                 w["sentence_translation"])
                for w in words
            ],
        )
        conn.commit()
    return session_id


def save_score(session_id, score, total):
    """Save a quiz score for the given session."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    with closing(sqlite3.connect(DB_FILE)) as conn:
        conn.execute(
            "INSERT INTO quiz_results (session_id, score, total, taken_at) "
            "VALUES (?, ?, ?, ?)",
            (session_id, score, total, now),
        )
        conn.commit()


def get_sessions():
    """Return every saved session as a list of dicts, newest first."""
    with closing(sqlite3.connect(DB_FILE)) as conn:
        rows = conn.execute(
            "SELECT id, language, topic, created_at FROM sessions ORDER BY id DESC"
        ).fetchall()
    return [
        {"id": r[0], "language": r[1], "topic": r[2], "created_at": r[3]}
        for r in rows
    ]


def get_session_details(session_id):
    """Return (words, quiz results) for one saved session."""
    with closing(sqlite3.connect(DB_FILE)) as conn:
        word_rows = conn.execute(
            "SELECT word, translation, sentence, sentence_translation "
            "FROM words WHERE session_id = ?", (session_id,)
        ).fetchall()
        result_rows = conn.execute(
            "SELECT score, total, taken_at FROM quiz_results "
            "WHERE session_id = ? ORDER BY id", (session_id,)
        ).fetchall()
    words = [
        {"word": r[0], "translation": r[1], "sentence": r[2],
         "sentence_translation": r[3]}
        for r in word_rows
    ]
    results = [{"score": r[0], "total": r[1], "taken_at": r[2]} for r in result_rows]
    return words, results


# ------------------------------------------------------------------------ GUI
class Window:
    """The main app window. Each screen just replaces what's in one frame."""

    def __init__(self):
        """Set up the database, the window, and show the first screen."""
        init_db()
        self.window = tk.Tk()
        self.window.title("Vocabulary Quest")
        self.window.geometry("700x520")

        self.language = ""
        self.topic = ""
        self.words = []
        self.session_id = None
        self.questions = []
        self.user_answers = []
        self.current_q = 0
        self.choice_var = tk.StringVar()

        self.container = tk.Frame(self.window, padx=15, pady=15)
        self.container.pack(fill=tk.BOTH, expand=True)
        self.show_setup()
        self.window.mainloop()

    def clear(self):
        """Wipe the current screen."""
        for widget in self.container.winfo_children():
            widget.destroy()

    def make_text_box(self, parent, height=18):
        """Make a scrollable Text box and return it."""
        frame = tk.Frame(parent)
        frame.pack(fill=tk.BOTH, expand=True, pady=5)
        scrollbar = tk.Scrollbar(frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        text = tk.Text(frame, width=75, height=height, wrap=tk.WORD,
                       yscrollcommand=scrollbar.set)
        text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=text.yview)
        return text

    def run_in_background(self, task, on_done, message):
        """Run a slow task in a thread so the window doesn't freeze.

        When it finishes, on_done(result, error) gets called.
        """
        self.clear()
        tk.Label(self.container, text=message, font=("Arial", 14)).pack(pady=100)
        outcome = {"done": False, "result": None, "error": None}

        def worker():
            try:
                outcome["result"] = task()
            except Exception as err:
                outcome["error"] = err
            outcome["done"] = True

        def poll():
            if outcome["done"]:
                on_done(outcome["result"], outcome["error"])
            else:
                self.window.after(100, poll)

        threading.Thread(target=worker, daemon=True).start()
        poll()

    def show_setup(self):
        """Show the home screen where you pick a language and topic."""
        self.clear()
        tk.Label(self.container, text="Vocabulary Quest",
                 font=("Arial", 20, "bold")).grid(row=0, column=0, sticky=tk.W, pady=10)
        tk.Label(self.container, text="Enter language (e.g., Spanish):").grid(
            row=1, column=0, sticky=tk.W)
        self.language_entry = tk.Entry(self.container, width=30)
        self.language_entry.grid(row=2, column=0, sticky=tk.W, pady=(0, 10))
        tk.Label(self.container, text="Enter topic (e.g., food, travel, school):").grid(
            row=3, column=0, sticky=tk.W)
        self.topic_entry = tk.Entry(self.container, width=30)
        self.topic_entry.grid(row=4, column=0, sticky=tk.W, pady=(0, 10))
        tk.Button(self.container, text="START LEARNING", width=18,
                  command=self.handle_start).grid(row=5, column=0, sticky=tk.W, pady=3)
        tk.Button(self.container, text="VIEW SAVED RESULTS", width=18,
                  command=self.show_history).grid(row=6, column=0, sticky=tk.W, pady=3)

    def handle_start(self):
        """Check the inputs, then ask Gemini for vocabulary."""
        language = self.language_entry.get().strip()
        topic = self.topic_entry.get().strip()
        if not language or not topic:
            messagebox.showwarning("Missing info", "Please enter a language and a topic.")
            return
        self.language, self.topic = language, topic
        self.run_in_background(
            lambda: generate_vocabulary(language, topic),
            self.on_vocab_ready,
            f"Generating {language} words about '{topic}'...",
        )

    def on_vocab_ready(self, result, error):
        """Save and show the words, or show an error if something broke."""
        if error:
            messagebox.showerror("Error", str(error))
            self.show_setup()
            return
        self.words = result
        self.session_id = save_session(self.language, self.topic, self.words)
        self.show_vocab()

    def show_vocab(self):
        """Show the 10 words with their sentences and translations."""
        self.clear()
        tk.Label(self.container, text=f"{self.language} - {self.topic}",
                 font=("Arial", 16, "bold")).pack(anchor=tk.W)
        text = self.make_text_box(self.container)
        for i, w in enumerate(self.words, start=1):
            text.insert(tk.END, f"{i}. {w['word']}  =  {w['translation']}\n")
            text.insert(tk.END, f"    {w['sentence']}\n")
            text.insert(tk.END, f"    ({w['sentence_translation']})\n\n")
        text.config(state=tk.DISABLED)
        buttons = tk.Frame(self.container)
        buttons.pack(anchor=tk.W)
        tk.Button(buttons, text="TAKE QUIZ", width=12,
                  command=self.handle_quiz_start).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(buttons, text="HOME", width=12,
                  command=self.show_setup).pack(side=tk.LEFT)

    def handle_quiz_start(self):
        """Ask Gemini to make a quiz from the current words."""
        self.run_in_background(
            lambda: generate_quiz(self.language, self.words),
            self.on_quiz_ready,
            "Generating your quiz...",
        )

    def on_quiz_ready(self, result, error):
        """Start the quiz at question 1, or show an error if it failed."""
        if error:
            messagebox.showerror("Error", str(error))
            self.show_vocab()
            return
        self.questions = result
        self.user_answers = [""] * len(self.questions)
        self.current_q = 0
        self.show_question()

    def show_question(self):
        """Show the current question with its answer choices."""
        self.clear()
        q = self.questions[self.current_q]
        total = len(self.questions)
        tk.Label(self.container, text=f"Question {self.current_q + 1} of {total}",
                 font=("Arial", 12, "bold")).pack(anchor=tk.W)
        tk.Label(self.container, text=q["question"], wraplength=640,
                 justify=tk.LEFT, font=("Arial", 13)).pack(anchor=tk.W, pady=10)
        self.choice_var = tk.StringVar(value=self.user_answers[self.current_q])
        for option in q["options"]:
            tk.Radiobutton(self.container, text=option, value=option,
                           variable=self.choice_var, wraplength=620,
                           justify=tk.LEFT).pack(anchor=tk.W, pady=2)

        buttons = tk.Frame(self.container)
        buttons.pack(anchor=tk.W, pady=15)
        if self.current_q > 0:
            tk.Button(buttons, text="PREVIOUS", width=10,
                      command=self.handle_previous).pack(side=tk.LEFT, padx=(0, 8))
        if self.current_q < total - 1:
            tk.Button(buttons, text="NEXT", width=10,
                      command=self.handle_next).pack(side=tk.LEFT)
        else:
            tk.Button(buttons, text="SUBMIT", width=10,
                      command=self.handle_submit).pack(side=tk.LEFT)

    def handle_previous(self):
        """Remember the current answer and go back a question."""
        self.user_answers[self.current_q] = self.choice_var.get()
        self.current_q -= 1
        self.show_question()

    def handle_next(self):
        """Remember the current answer and move on to the next question."""
        self.user_answers[self.current_q] = self.choice_var.get()
        self.current_q += 1
        self.show_question()

    def handle_submit(self):
        """Make sure everything's answered, then grade, save and show results."""
        self.user_answers[self.current_q] = self.choice_var.get()
        if "" in self.user_answers:
            first = self.user_answers.index("") + 1
            messagebox.showwarning("Unanswered", f"Question {first} still needs an answer.")
            self.current_q = first - 1
            self.show_question()
            return
        score = grade_quiz(self.questions, self.user_answers)
        save_score(self.session_id, score, len(self.questions))
        self.show_results(score)

    def show_results(self, score):
        """Show the final score along with the correct answers."""
        self.clear()
        total = len(self.questions)
        tk.Label(self.container, text=f"Your score: {score} / {total}",
                 font=("Arial", 18, "bold")).pack(anchor=tk.W)
        text = self.make_text_box(self.container)
        for i, (q, chosen) in enumerate(zip(self.questions, self.user_answers), start=1):
            mark = "Correct" if chosen == q["answer"] else "Wrong"
            text.insert(tk.END, f"{i}. {q['question']}\n")
            text.insert(tk.END, f"    Your answer: {chosen}  [{mark}]\n")
            text.insert(tk.END, f"    Correct answer: {q['answer']}\n\n")
        text.config(state=tk.DISABLED)
        buttons = tk.Frame(self.container)
        buttons.pack(anchor=tk.W)
        tk.Button(buttons, text="RETAKE QUIZ", width=12,
                  command=self.handle_quiz_start).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(buttons, text="HOME", width=12,
                  command=self.show_setup).pack(side=tk.LEFT)

    def show_history(self):
        """Show past sessions. Click one to see its words and scores."""
        self.clear()
        tk.Label(self.container, text="Saved Results",
                 font=("Arial", 16, "bold")).pack(anchor=tk.W)
        self.sessions = get_sessions()
        self.session_list = tk.Listbox(self.container, height=6, width=70)
        self.session_list.pack(anchor=tk.W, pady=5)
        for s in self.sessions:
            self.session_list.insert(
                tk.END, f"{s['created_at']}  |  {s['language']}  |  {s['topic']}")
        self.session_list.bind("<<ListboxSelect>>", self.handle_session_select)
        self.history_text = self.make_text_box(self.container, height=12)
        if not self.sessions:
            self.history_text.insert(tk.END, "Nothing saved yet.")
        tk.Button(self.container, text="HOME", width=12,
                  command=self.show_setup).pack(anchor=tk.W)

    def handle_session_select(self, event=None):
        """Fill the text box with the words and scores of the clicked session."""
        selection = self.session_list.curselection()
        if not selection:
            return
        session = self.sessions[selection[0]]
        words, results = get_session_details(session["id"])
        text = self.history_text
        text.delete("1.0", tk.END)
        text.insert(tk.END, f"{session['language']} - {session['topic']}\n\n")
        text.insert(tk.END, "Quiz scores:\n")
        if results:
            for r in results:
                text.insert(tk.END, f"  {r['taken_at']}: {r['score']} / {r['total']}\n")
        else:
            text.insert(tk.END, "  (haven't taken the quiz yet)\n")
        text.insert(tk.END, "\nVocabulary:\n")
        for w in words:
            text.insert(tk.END, f"  {w['word']} = {w['translation']}\n")
            text.insert(tk.END, f"      {w['sentence']} ({w['sentence_translation']})\n")


if __name__ == "__main__":
    main_window = Window()