package com.example.voicememo.car

import android.Manifest
import android.content.pm.PackageManager
import androidx.car.app.CarContext
import androidx.car.app.CarToast
import androidx.car.app.Screen
import androidx.car.app.model.Action
import androidx.car.app.model.ActionStrip
import androidx.car.app.model.CarColor
import androidx.car.app.model.Pane
import androidx.car.app.model.PaneTemplate
import androidx.car.app.model.Row
import androidx.car.app.model.Template
import androidx.car.app.versioning.CarAppApiLevels
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.example.voicememo.recording.RecorderController
import com.example.voicememo.settings.CarPreferences
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.launch

/** The one car screen: recording status with Record/Stop and Pause/Resume. */
internal class RecorderScreen(
    carContext: CarContext,
    private val recorder: RecorderController,
    private val preferences: CarPreferences,
    private val carMicrophoneAvailable: Boolean,
) : Screen(carContext) {
    private var ui = recorder.state.value.toCarUi()

    init {
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                recorder.state
                    .map { it.toCarUi() }
                    .distinctUntilChanged()
                    .collect { next ->
                        ui = next
                        invalidate()
                    }
            }
        }
    }

    // The title and action-strip setters are deprecated in favour of a header
    // that older Android Auto versions do not understand.
    @Suppress("DEPRECATION")
    override fun onGetTemplate(): Template {
        val usesCarMicrophone = carMicrophoneAvailable && preferences.carMicrophoneEnabled
        val pane = Pane.Builder()
            .addRow(
                Row.Builder()
                    .setTitle(ui.status)
                    .apply { if (ui.detail.isNotEmpty()) addText(ui.detail) }
                    .build(),
            )
            .addRow(
                Row.Builder()
                    .setTitle("Microphone")
                    .addText(if (usesCarMicrophone) "Car" else "Phone")
                    .build(),
            )
        ui.primaryAction?.let { pane.addAction(action(it, primary = true)) }
        ui.secondaryAction?.let { pane.addAction(action(it, primary = false)) }

        val template = PaneTemplate.Builder(pane.build())
            .setTitle("Voice Memo")
            .setHeaderAction(Action.APP_ICON)
        if (carMicrophoneAvailable && ui.microphoneSwitchAllowed) {
            template.setActionStrip(
                ActionStrip.Builder()
                    .addAction(
                        Action.Builder()
                            .setTitle(if (usesCarMicrophone) "Use phone mic" else "Use car mic")
                            .setOnClickListener {
                                preferences.carMicrophoneEnabled = !usesCarMicrophone
                                invalidate()
                            }
                            .build(),
                    )
                    .build(),
            )
        }
        return template.build()
    }

    private fun action(action: CarRecorderAction, primary: Boolean): Action {
        val builder = Action.Builder()
            .setTitle(action.label)
            .setOnClickListener { perform(action) }
        if (primary && carContext.carAppApiLevel >= CarAppApiLevels.LEVEL_4) {
            builder.setFlags(Action.FLAG_PRIMARY)
            if (action == CarRecorderAction.RECORD) builder.setBackgroundColor(CarColor.RED)
        }
        return builder.build()
    }

    private fun perform(action: CarRecorderAction) {
        when (action) {
            CarRecorderAction.RECORD -> startRecording()
            CarRecorderAction.STOP -> recorder.stop()
            CarRecorderAction.PAUSE -> recorder.pause()
            CarRecorderAction.RESUME -> recorder.resume()
        }
    }

    private fun startRecording() {
        val permission = Manifest.permission.RECORD_AUDIO
        if (ContextCompat.checkSelfPermission(carContext, permission) != PackageManager.PERMISSION_GRANTED) {
            showToast("Allow the microphone on your phone")
            carContext.requestPermissions(listOf(permission)) { granted, _ ->
                if (permission in granted) startRecording()
            }
            return
        }
        runCatching { recorder.start() }
            .onFailure { showToast("Open Voice Memo on the phone to start recording") }
    }

    private fun showToast(message: String) {
        CarToast.makeText(carContext, message, CarToast.LENGTH_LONG).show()
    }
}
