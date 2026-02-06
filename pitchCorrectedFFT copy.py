import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
import sounddevice as sd
from matplotlib.animation import FuncAnimation
import threading
from scipy.interpolate import interp1d
from matplotlib.widgets import Slider


# CONSTANTS
CHUNKSIZE = 2048 # affects quality of wave
Y_MIN = 0 # y axis start
Y_MAX = 30 # y axis end
X_MIN = 0 # x axis start
X_MAX = 17000 # x axis end
SMOOTHFACTOR = 0.9 # 0.1-0.9 the higher the number the smoother (slower)
# THRESHOLD_DB = Y_MAX - 10 
# TOLERANCE_CENTS = 25 # 1 semitone == 100 cents

# Slider adjustable pitch correction (with initial values)
responseTimeMs = 200
toleranceCents = 25

# GLOBALS
smoothOg = None
smoothShifted = None
audioPlaying = True
correctionHistory = {}

# frequency to musical note name
def freqToNote(freq):
    # freq = peak index
    if freq == 0: # if freq == 0 return as is
        return ""

    A4 = 440.0 # reference note (MIDI 69)
    # declare note names
    NOTES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    # calc MIDI note number for given freq
    # round to the nearest MIDI note
    midi = int(round(69 + 12 * np.log2(freq / A4)))

    # octave is every 12 MIDI note numbers
    note = NOTES[midi % 12]
    octave = midi // 12 - 1
    return f"{note}{octave}"



# snaps the frequency to the nearest note
def snapNote(freq, tolerance):
    # freq = peak index
    # tolerance = threshold in cents -> must be about the threshold to affect
    if freq <= 0:
        return freq
    A4 = 440.0 # reference note (MIDI 69)
    midi = 69 + 12 * np.log2(freq / A4) # calc MIDI note number
    nearestMIDI = round(midi) # round to nearest note
    centsDiff = (midi - nearestMIDI) * 100 # find the difference between OG calculation and rounded
    if abs(centsDiff) <= tolerance: # if within tolerance
        return A4 * 2 ** ((nearestMIDI - 69) / 12) # return to og frequncy and return
    return freq # else return the exact MIDI note frequency



# updates FFT
# called every chunk
def updateFFT(frame, ax, lineOG , lineShifted, data, sampleRate):
    # frame = current frame number (determines which chunk we're looking at)
    # ax = axes object
    # lineOG = original line
    # lineShifted = pitch corrected line
    # data = current audio data
    # sampleRate = sampe rate
    global smoothOg, smoothShifted, audioPlaying 

    # no update if audio is not playing
    if not audioPlaying:
        return lineOG, lineShifted

    # select chunk of data
    # based on current frame and CHUNKSIZE
    chunk = data[frame * CHUNKSIZE: (frame + 1) * CHUNKSIZE]
    # adds padding if the chunk is smaller than the chunk size
    if len(chunk) < CHUNKSIZE:
        chunk = np.pad(chunk, (0, CHUNKSIZE - len(chunk)))

    # craete hanning window
    window = np.hanning(len(chunk))
    chunk = chunk * window

    # calculate FFT
    fftData = np.fft.fft(chunk) # perform FFT
    fftFreq = np.fft.fftfreq(len(chunk), 1 / sampleRate) # create bins
    # only take positive frequencies
    posFFT = np.abs(fftData[:len(chunk) // 2])
    posFreqs = fftFreq[:len(chunk) // 2]

    posFFT[0] = 0 # set DC component
    posFFT = 20 * np.log10(posFFT) # convert to DB
    posFFT = np.clip(posFFT, Y_MIN, Y_MAX) # clip frequencies so it always fit on the graph

    # smooth the line
    # amount of smoothing determiend by SMOOTHFACTOR
    if smoothOg is None:
        smoothOg = posFFT
    else:
        smoothOg = SMOOTHFACTOR * smoothOg + (1 - SMOOTHFACTOR) * posFFT

    posFFT = smoothOg

    # PITCH CORRECTION FEATURE
    # make copy of data so we don't lose the OG data
    correctedFFT = posFFT.copy()
    correctedFreq = posFreqs.copy()
    # current time in ms
    currentTime = frame * (CHUNKSIZE / sampleRate) * 1000
    # noise threshold
    peakIndices = np.where(posFFT > (Y_MIN + 1))[0]


    for index in peakIndices: # iterate for each peak index
        freq = posFreqs[index]
        amp = posFFT[index] # amplitude
        # TOLERANCE FEATURE
        correctedFreq = snapNote(freq, toleranceCents) # attempt to correct freq

        # RESPONSE TIME FEATURE
        # if correction took place
        if correctedFreq != freq:
            lastCorrectionTime = correctionHistory.get(index, None) # check when the last time a correction occured

            # apply correction only if response time has passed
            if lastCorrectionTime is None or (currentTime - lastCorrectionTime >= responseTimeMs):
                nearestBin = np.argmin(np.abs(posFreqs - correctedFreq))
                correctedFFT[nearestBin] = max(correctedFFT[nearestBin], amp)
                correctionHistory[index] = currentTime
        else:
            correctionHistory.pop(index, None)

    # SMOOTHING FEATURE
    # smooth pitch corrected line
    if smoothShifted is None:
        smoothShifted = correctedFFT
    else:
        smoothShifted = SMOOTHFACTOR * smoothShifted + (1 - SMOOTHFACTOR) * correctedFFT

    shiftedFFT = smoothShifted

    # update plot with new segment of line
    lineOG.set_data(posFreqs, posFFT)
    lineShifted.set_data(posFreqs, shiftedFFT)

    return lineOG, lineShifted



# plays audio
def playAudio(data, sampleRate):
    sd.play(data, sampleRate)
    sd.wait() # 

# stops audio
def stopAudio(event):
    global audioPlaying
    audioPlaying = False # stop audio
    sd.stop() # stop sound device
    plt.close() # close plot



# creates the graph
def FFTvisualizer(wavFile):
    # wavFile = WAV file name
    # WAV file must be in the same folder as this project

    data, sampleRate = sf.read(wavFile) # read sound file (sf)

    # take only left channel if file is stereo
    if len(data.shape) == 2:
        data = data[:, 0]

    # create labels for plot
    fig, ax = plt.subplots(figsize=(20, 7))
    ax.set_xlim(X_MIN, X_MAX) # set X axis range
    ax.set_ylim(Y_MIN, Y_MAX) # set Y axis range
    ax.set_xlabel('Frequency (Hz)') # X axis label
    ax.set_ylabel('Magnitude (dB)') # Y axis label
    ax.set_title(f'Live FFT of {wavFile} (with pitch correction)')

    # characteristics of the 2 lines
    line, = ax.plot([], [], lw=2, color='blue', label='Original') # plot original FFT line
    shiftedLine, = ax.plot([], [], lw=1, color='orange', label='Pitch Corrected') # plot pitch shifted FFT line
    ax.legend() # generate legend on plot

    # animate graph by calling updateFFT unction
    ani = FuncAnimation(
        fig, updateFFT, fargs=(ax, line, shiftedLine, data, sampleRate),
        frames=range(len(data) // CHUNKSIZE), interval=50, blit=True
    )
    
    # adjust layout to make room for sliders
    plt.subplots_adjust(bottom=0.25)

    # slider axes
    responseAX = plt.axes([0.2, 0.1, 0.65, 0.03]) # response slider
    tolAx = plt.axes([0.2, 0.05, 0.65, 0.03]) # tolerance slider

    # create sliders
    responseSlider = Slider(responseAX, 'Response (ms)', 0, 1000, valinit=responseTimeMs) # response
    tolSlider = Slider(tolAx, 'Tolerance (cents)', 0, 100, valinit=toleranceCents) # tolerance

    # updates sliders
    def updateSliders(val):
        global responseTimeMs, toleranceCents
        responseTimeMs = responseSlider.val
        toleranceCents = tolSlider.val

    responseSlider.on_changed(updateSliders)
    tolSlider.on_changed(updateSliders)


    # play audio from WAV file being analyzed
    # create a seperate thread so the animation and audio do not interfere with each other
    audioThread = threading.Thread(target=playAudio, args=(data, sampleRate))
    audioThread.start()

    fig.canvas.mpl_connect('close_event', stopAudio)

    plt.show()


#
# Call the visualizer
#
FFTvisualizer('HOMERUN.wav')
#
#
