# database set up for the Wildfire Detection project
# the database will store results such as modelid, model, timestamp, accuracy, precision, recall, f1-score

import sqlite3

# create the database file
def get_db_connection():
    conn = sqlite3.connect('wildfire_detection.db')
    conn.row_factory = sqlite3.Row  # convert database rows to dictionaries when fetching data
    return conn

def create_tables():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS models (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model TEXT NOT NULL,
            datetime TEXT NOT NULL,
            accuracy REAL NOT NULL,
            precision REAL NOT NULL,
            recall REAL NOT NULL,
            f1_score REAL NOT NULL
        )
    ''')
    
    conn.commit()
    conn.close()

create_tables()