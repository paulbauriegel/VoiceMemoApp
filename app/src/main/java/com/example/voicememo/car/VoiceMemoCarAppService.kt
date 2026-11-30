package com.example.voicememo.car

import android.content.Intent
import android.content.pm.ApplicationInfo
import androidx.car.app.CarAppService
import androidx.car.app.Screen
import androidx.car.app.Session
import androidx.car.app.media.CarAudioRecord
import androidx.car.app.validation.HostValidator
import androidx.car.app.versioning.CarAppApiLevels
import androidx.lifecycle.DefaultLifecycleObserver
import androidx.lifecycle.LifecycleOwner
import com.example.voicememo.VoiceMemoApplication
import com.example.voicememo.recording.CaptureSource
import com.example.voicememo.recording.CarMicrophoneBridge

/** Shows a record screen on Android Auto. */
class VoiceMemoCarAppService : CarAppService() {
    override fun createHostValidator(): HostValidator =
        if (applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE != 0) {
            HostValidator.ALLOW_ALL_HOSTS_VALIDATOR
        } else {
            // Only Android Auto and the other known car hosts may connect.
            HostValidator.Builder(applicationContext)
                .addAllowedHosts(androidx.car.app.R.array.hosts_allowlist_sample)
                .build()
        }

    override fun onCreateSession(): Session = VoiceMemoCarSession()
}

internal class VoiceMemoCarSession : Session() {
    override fun onCreateScreen(intent: Intent): Screen {
        val container = (carContext.applicationContext as VoiceMemoApplication).container
        val carMicrophoneAvailable = carContext.carAppApiLevel >= CarAppApiLevels.LEVEL_5
        if (carMicrophoneAvailable) {
            val open: () -> CaptureSource = {
                CarMicrophoneCaptureSource(CarAudioRecord.create(carContext))
            }
            CarMicrophoneBridge.open = open
            lifecycle.addObserver(
                object : DefaultLifecycleObserver {
                    override fun onDestroy(owner: LifecycleOwner) {
                        if (CarMicrophoneBridge.open === open) CarMicrophoneBridge.open = null
                    }
                },
            )
        }
        return RecorderScreen(
            carContext = carContext,
            recorder = container.recorderController,
            preferences = container.carPreferences,
            carMicrophoneAvailable = carMicrophoneAvailable,
        )
    }
}
