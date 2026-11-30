package com.example.voicememo.settings

import android.content.Context

class CarPreferences(
    context: Context,
) {
    private val preferences = context.applicationContext.getSharedPreferences(
        PREFERENCES_NAME,
        Context.MODE_PRIVATE,
    )

    /** Records from the car's microphone instead of the phone's while Android Auto is connected. */
    var carMicrophoneEnabled: Boolean
        get() = preferences.getBoolean(KEY_CAR_MICROPHONE_ENABLED, false)
        set(value) {
            preferences.edit().putBoolean(KEY_CAR_MICROPHONE_ENABLED, value).apply()
        }

    private companion object {
        const val PREFERENCES_NAME = "car_settings"
        const val KEY_CAR_MICROPHONE_ENABLED = "car_microphone_enabled"
    }
}
