package com.example.voicememo.car

import android.annotation.SuppressLint
import android.media.AudioRecord
import androidx.car.app.media.CarAudioRecord
import com.example.voicememo.recording.CaptureSource
import com.example.voicememo.recording.Pcm16ByteAssembler

/** The car's microphone as delivered by the Android Auto host: 16 kHz mono PCM16. */
internal class CarMicrophoneCaptureSource(
    private val record: CarAudioRecord,
) : CaptureSource {
    override val sampleRate: Int = CarAudioRecord.AUDIO_CONTENT_SAMPLING_RATE
    override val description: String = "car microphone"

    private val assembler = Pcm16ByteAssembler()
    private val bytes = ByteArray(CarAudioRecord.AUDIO_CONTENT_BUFFER_SIZE)

    @Volatile
    private var started = false

    // The recording service checks RECORD_AUDIO before it opens any source.
    @SuppressLint("MissingPermission")
    override fun start() {
        assembler.reset()
        record.startRecording()
        started = true
    }

    override fun read(samples: ShortArray): Int {
        var written = 0
        // One host read is only a few milliseconds of audio; gather a full
        // buffer so the service updates as often as it does for the phone.
        while (samples.size - written > bytes.size / 2) {
            val read = try {
                record.read(bytes, 0, bytes.size)
            } catch (_: RuntimeException) {
                -1
            }
            if (read < 0) {
                if (written > 0) return written
                // Stopped by the service (pause, stop) or ended by the car.
                return if (started) AudioRecord.ERROR_DEAD_OBJECT else AudioRecord.ERROR_INVALID_OPERATION
            }
            written += assembler.assemble(bytes, read, samples, written)
        }
        return written
    }

    override fun stop() {
        started = false
        record.stopRecording()
    }

    override fun release() = Unit
}
