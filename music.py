import numpy as np
from music21 import stream, note, chord, midi
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

print("🎵 Setting up Music Generation Pipeline...")

sequence_length = 20
num_unique_notes = 50  
total_notes = 1000

x_data = np.random.randint(0, num_unique_notes, (total_notes, sequence_length))
y_data = np.random.randint(0, num_unique_notes, (total_notes,))
y_data = tf.keras.utils.to_categorical(y_data, num_classes=num_unique_notes)

model = Sequential([
    LSTM(128, input_shape=(sequence_length, 1), return_sequences=True),
    Dropout(0.2),
    LSTM(128),
    Dropout(0.2),
    Dense(num_unique_notes, activation='softmax')
])

model.compile(loss='categorical_crossentropy', optimizer='adam')
print("Model compiled successfully. Skipping extensive training for quick generation test...")

x_data_reshaped = np.reshape(x_data, (x_data.shape[0], x_data.shape[1], 1))

model.fit(x_data_reshaped[:50], y_data[:50], epochs=1, batch_size=16, verbose=0)

print("Generating new music sequence notes...")
seed_pattern = list(x_data[0])
generated_notes = []

for note_index in range(30):
    prediction_input = np.reshape(seed_pattern, (1, len(seed_pattern), 1))
    prediction = model.predict(prediction_input, verbose=0)
    
    index = np.argmax(prediction)
    generated_notes.append(index)
    
    seed_pattern.append(index)
    seed_pattern = seed_pattern[1:]

output_stream = stream.Stream()

for offset, pattern in enumerate(generated_notes):
    if pattern % 2 == 0:
        new_note = note.Note(f"C{int(pattern % 7) + 3}")
        new_note.offset = offset
        output_stream.insert(new_note)
    else:
        new_chord = chord.Chord(["C4", "E4", "G4"])
        new_chord.offset = offset
        output_stream.insert(new_chord)

output_file = "generated_output.mid"
mf = midi.translate.streamToMidiFile(output_stream)
mf.open(output_file, 'wb')
mf.write()
mf.close()

print(f"🎉 Success! Generated music saved as audio track: '{output_file}' inside your current directory.")