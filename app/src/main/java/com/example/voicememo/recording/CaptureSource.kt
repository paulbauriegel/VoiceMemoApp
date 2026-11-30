package com.example.voicememo.recording

import android.media.AudioRecord

/**
 * Mono PCM16 microphone the recording service reads from.
 *
 * [read] follows the [AudioRecord] convention: a positive sample count, or a
 * negative `AudioRecord.ERROR_*` code.
 */
internal interface CaptureSource {
    val sampleRate: Int
    val description: String

    fun start()

    /** Blocks until samples arrive. */
    fun read(samples: ShortArray): Int

    /** Stops delivering samples; [start] may be called again. */
    fun stop()

    fun release()
}

internal class AudioRecordCaptureSource(
    private val recorder: AudioRecord,
    override val sampleRate: Int,
) : CaptureSource {
    override val description: String
        get() = "input type=${recorder.routedDevice?.type}"

    override fun start() = recorder.startRecording()

    override fun read(samples: ShortArray): Int =
        recorder.read(samples, 0, samples.size, AudioRecord.READ_BLOCKING)

    override fun stop() = recorder.stop()

    override fun release() = recorder.release()
}

/**
 * Hands the car's microphone to the recording service while an Android Auto
 * session exists. The car session owns the only context that can open it.
 */
internal object CarMicrophoneBridge {
    @Volatile
    var open: (() -> CaptureSource)? = null
}

/**
 * Reassembles little-endian PCM16 samples from byte reads that may end in the
 * middle of a sample.
 */
internal class Pcm16ByteAssembler {
    private var pendingLowByte = -1

    /** Writes samples from [offset] on and returns how many were written. */
    fun assemble(bytes: ByteArray, length: Int, samples: ShortArray, offset: Int = 0): Int {
        var written = offset
        var index = 0
        if (pendingLowByte >= 0 && length > 0) {
            samples[written++] = sample(pendingLowByte, bytes[0])
            pendingLowByte = -1
            index = 1
        }
        while (index + 1 < length) {
            samples[written++] = sample(bytes[index].toInt() and 0xFF, bytes[index + 1])
            index += 2
        }
        if (index < length) pendingLowByte = bytes[index].toInt() and 0xFF
        return written - offset
    }

    fun reset() {
        pendingLowByte = -1
    }

    private fun sample(lowByte: Int, highByte: Byte): Short =
        ((highByte.toInt() shl 8) or lowByte).toShort()
}
