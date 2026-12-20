# Installing Voice Memo for Android Auto

Date: 2026-12-20. Tested with a Pixel 7 Pro, Android Auto 18.2 and a 2018 Volkswagen (TechniSat MIB Standard2, USB).

Voice Memo can appear in the car in two forms, chosen at build time with the Gradle property `androidAutoMode`. Which one Android Auto shows in a real car depends on how the app was installed.

## The two modes

| Mode | What the car shows | Microphone |
|---|---|---|
| `template` (default) | A record screen built with the Android for Cars App Library | Car or phone, switchable on the screen |
| `media` | A media app that lists recordings; the first entry starts and stops a recording | Phone |

```bash
./gradlew :app:assembleDebug -PandroidAutoMode=template
```

```bash
./gradlew :app:assembleDebug -PandroidAutoMode=media
```

Gradle needs the Android Studio JDK: set `JAVA_HOME="/Applications/Android Studio.app/Contents/jbr/Contents/Home"` first.

## What works where

| Host | `media` build | `template` build |
|---|---|---|
| Android Auto in a real car, plain `adb install` | Works with "Unknown sources" on | Denied |
| Android Auto in a real car, Play-marked install (below) | Not needed | Not yet confirmed in the car |
| Google's Desktop Head Unit | Works | Works |
| AARE (open-source Android Auto replacement) | Works in debug builds | Works |

Android Auto's "Unknown sources" developer setting covers media, messaging and parked apps. It does not cover Car App Library apps: in a real car those must have Google Play recorded as their install source. A sideloaded template build is rejected with these log lines:

```
Finsky: PlayGearheadService com.example.voicememo, app owners empty
CAR.VALIDATOR: Package DENIED; failed all other checks [com.example.voicememo]
```

The Desktop Head Unit accepts the same build, so it says nothing about real-car behaviour of the template mode.

## Prerequisites on the phone

1. In Android Auto's settings, tap "Version and permission info" ten times to enable developer mode.
2. In the three-dot menu, open "Developer settings" and tick "Unknown sources".

That is all the `media` build needs. Install it normally:

```bash
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

## Installing the template build with the Play mark

Android records two things at install time: the installing package and the initiating package. Android Auto accepts a Car App Library app when the installer is `com.android.vending` and the initiator is Play or the system package installer. A plain `adb install` records the shell as initiator and no installer.

The mark can only be set during an install, so the phone's own package installer is started from adb with Play named as the installer. The method is taken from [UnknownAuto](https://github.com/GitMag/UnknownAuto).

**Never uninstall Voice Memo to do this.** The steps below update the app in place and keep the recordings. The new APK must be signed with the same key as the installed app and must not have a lower version code.

1. Copy the APK to the phone. The debug APK is about 3.4 GB, so this takes a few minutes over Wi-Fi.

   ```bash
   adb push app/build/outputs/apk/debug/app-debug.apk /sdcard/Download/voicememo-template.apk
   ```

2. Make the media store index the file, then look up its id.

   ```bash
   adb shell "content call --uri content://media --method scan_file --arg /storage/emulated/0/Download/voicememo-template.apk"
   ```

   ```bash
   adb shell "content query --uri content://media/external/file --projection _id:_data --where \"_data='/storage/emulated/0/Download/voicememo-template.apk'\""
   ```

3. Start the system installer on that id (replace `<id>`).

   ```bash
   adb shell am start \
     -n com.google.android.packageinstaller/com.android.packageinstaller.InstallStart \
     -a android.intent.action.INSTALL_PACKAGE \
     -d content://media/external/file/<id> \
     -t application/vnd.android.package-archive \
     --grant-read-uri-permission \
     --es android.intent.extra.INSTALLER_PACKAGE_NAME com.android.vending \
     --ez android.intent.extra.NOT_UNKNOWN_SOURCE true \
     --ei android.intent.extra.INSTALL_REASON 1 \
     --es android.intent.extra.REFERRER_NAME android-app://com.android.vending
   ```

4. On the phone, open "Package installer" (it may open behind the current app; check recent apps). It shows "Preparing app…" for about three minutes while it copies the APK, then asks to update. Tap **Update**.

5. Check the result.

   ```bash
   adb shell dumpsys package com.example.voicememo | grep -E "installerPackageName|initiatingPackageName"
   ```

   Expected:

   ```
   installerPackageName=com.android.vending
   initiatingPackageName=com.google.android.packageinstaller
   ```

6. Delete the copy from the phone.

   ```bash
   adb shell rm /sdcard/Download/voicememo-template.apk
   ```

The installer component in step 3 is the one on Pixel phones. On another phone, find it with:

```bash
adb shell cmd package resolve-activity --brief -a android.intent.action.INSTALL_PACKAGE -d content://x/y.apk -t application/vnd.android.package-archive
```

### Limits

- A later `adb install -r` or `./gradlew installDebug` is expected to record the shell as the source again, which would remove the mark. Repeat the steps above for every build meant for the car. This has not been verified.
- The steps produced the expected mark on a Pixel 7 Pro. Whether Android Auto then shows the template screen in the car has not been confirmed yet.
- UnknownAuto notes that some Android 17 builds handle the mark differently. If step 5 shows another value, the install did not get the mark.

## Checking Android Auto's verdict

Android Auto validates apps when its launcher list is built (Android Auto settings → "Customise launcher") or when a car connects. Read the result with:

```bash
adb logcat -d | grep -E "CAR.VALIDATOR|PlayGearheadService" | grep voicememo
```

The log buffer holds roughly a minute by default. Before a car trip, enlarge it with `adb logcat -G 16M`.

## AARE as an alternative host

[AARE](https://github.com/prototux/AARE) replaces Android Auto on the phone and has no install-source check, so it runs the template build however it was installed. Debug builds of Voice Memo also accept it as a media controller.

While AARE is installed, it and Android Auto both respond when the USB cable is plugged in, and only one of them gets the car. To test Android Auto, do not let AARE take the connection.

## Recording with the phone locked

A recording that uses the car's microphone starts as a `mediaPlayback` foreground service, because Android refuses to start a `microphone` foreground service from the background. The phone-microphone path still needs the `microphone` type, so in `media` mode a recording may only start while Voice Memo is open on the phone.
