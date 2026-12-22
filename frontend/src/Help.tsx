// In-app help: the gestures and cards at a glance. Step by step: docs/MANUAL.md; in detail: docs/GUIDE.md.

const DOCS = 'https://github.com/thomasniebler/cammy/blob/main/docs'

function DocLink({ file, children }: { file: string; children: string }) {
  return <a href={`${DOCS}/${file}`} target="_blank" rel="noreferrer">{children}</a>
}

type Row = [string, string]

function Table({ head, rows }: { head: Row; rows: Row[] }) {
  return (
    <table className="help-table">
      <thead>
        <tr><th>{head[0]}</th><th>{head[1]}</th></tr>
      </thead>
      <tbody>
        {rows.map(([a, b]) => (
          <tr key={a}><td>{a}</td><td>{b}</td></tr>
        ))}
      </tbody>
    </table>
  )
}

export default function Help() {
  return (
    <div className="card help">
      <h1>What Cammy does</h1>
      <p>
        Cammy watches your hand through a webcam. Your index finger moves the mouse pointer,
        a pinch clicks and drags, and other gestures run commands you choose.
      </p>
      <p>
        New here? The <DocLink file="MANUAL.md">user manual</DocLink> goes step by step from the first
        picture to the virtual keyboard. This page is the short reference.
      </p>

      <h2>Mouse pointer</h2>
      <p>The pointer only reacts after you take control, so normal hand movement does nothing.</p>
      <Table
        head={['Gesture', 'What happens']}
        rows={[
          ['🖐 Open palm, held 0.5 s', 'Take control of the pointer'],
          ['☝️ Pointing', 'The pointer follows your index fingertip'],
          ['👌 Pinch (thumb tip to index tip)', 'Short pinch: left click. Held pinch: drag'],
          ['✌️ Peace, moved up or down', 'Scroll'],
          ['✊ Fist, held', 'Give control back'],
          ['Hand out of view for 3 s', 'Control is given back automatically'],
        ]}
      />
      <p>
        The "Pointer control" row under Metrics shows whether control is taken; on Hyprland a
        small indicator at the edge of the screen shows it too.
      </p>

      <h2>Motion gestures</h2>
      <p>
        These are movements, not hand shapes. They count while you have control of the pointer
        and do nothing until you choose a command for them under Gesture Mappings.
      </p>
      <Table
        head={['Gesture', 'How']}
        rows={[
          ['⬅️ ➡️ ⬆️ ⬇️ Swipe', 'Hold the open hand still, move it quickly in one direction, stop'],
          ['🤏 Grab', 'Close the open hand to a fist'],
        ]}
      />
      <p>
        A fist that stays closed gives pointer control back, so open the hand again right after a
        grab if you want to keep it.
      </p>

      <h2>Body poses</h2>
      <p>
        Cammy also watches your upper body and draws it as an orange skeleton. A pose counts
        after you hold it for half a second, with or without pointer control, and does nothing
        until you choose a command for it under Gesture Mappings.
      </p>
      <Table
        head={['Pose', 'How']}
        rows={[
          ['🙌 Both arms up', 'Both wrists above your head'],
          ['🙋 Left / right arm up', 'One wrist above your head'],
          ['🧍 T-pose', 'Both arms stretched out sideways at shoulder height'],
          ['↙️ ↘️ Leaning left / right', 'Tilt your shoulders by 15° or more'],
        ]}
      />

      <h2>Two cameras</h2>
      <p>
        With a second camera beside the first (<code>camera.second_device_index</code> and{' '}
        <code>camera.baseline_cm</code>, the distance between the lenses), Cammy works out how
        far away each hand is. The cameras calibrate themselves: move one hand slowly around the
        picture, near and far, until "Hand distance" under Metrics reaches 100 % and shows
        centimetres. If a camera is moved, the calibration starts again by itself. Both cameras
        must be the same model.
      </p>
      <p>
        The distance makes two more gestures possible, which work like the motion gestures:
      </p>
      <Table
        head={['Gesture', 'How']}
        rows={[
          ['🫸 Push', 'Hold the open hand still, move it 10 cm or more towards the camera, stop'],
          ['🫷 Pull', 'The same, away from the camera'],
        ]}
      />
      <p>
        Cammy checks the measurement on your palm: if it does not measure like a human hand, or
        changes its size with the distance, push and pull are locked. "Hand distance" and the "Not
        working" card then say why, for example a wrong <code>camera.baseline_cm</code>.
      </p>

      <h2>Virtual keyboard</h2>
      <p>
        With two cameras looking down on a table, Cammy draws a keyboard onto the table in the
        camera picture. Open it in the Virtual Keyboard card, lay one hand flat on the table until
        the keys appear, tap the five highlighted keys, then type with your index fingers. Lift the
        finger about 3 cm between taps. While it is open your hands do nothing else. It pauses or
        closes by itself when the measurement is not reliable, and{' '}
        <code>cammy-ctl disable</code> closes it at once.
      </p>

      <h2>Commands</h2>
      <p>
        A command is a key press (for example <code>volumeup</code> or <code>ctrl+shift+t</code>),
        a shell command or a web request. There are no commands to begin with: create them in
        the Commands card, then choose one per gesture in the Gesture Mappings card.
      </p>
      <p>
        Characters such as <code>z</code> or <code>ä</code> follow your keyboard layout. This
        needs <code>xkbcli</code> (libxkbcommon); without it only the Y/Z swap of QWERTZ layouts
        is applied and other layouts get US key positions. The setting{' '}
        <code>action.keyboard_layout</code> (for example <code>de</code>) overrides the detected
        layout.
      </p>
      <p>
        Gestures the pointer uses are marked "in use" there. With the default settings
        👍 thumbs up, 👎 thumbs down, the motion gestures, push, pull and the body poses are
        free for commands.
      </p>

      <h2>Cards on the main page</h2>
      <Table
        head={['Card', 'What it is for']}
        rows={[
          ['Camera picture', 'Live picture with detected hands, faces and the pointer track'],
          ['Camera / Screen', 'Which camera to use and which monitor the pointer covers'],
          ['Teach gestures', 'Record your own examples when a gesture is recognised badly'],
          ['Virtual Keyboard', 'Open and close the keyboard on your table (needs two cameras)'],
          ['Last Action', 'The command that ran last and its cooldown'],
          ['Commands', 'Create, edit and delete commands'],
          ['Gesture Mappings', 'Choose the command for each gesture'],
          ['Identities', 'Name the faces Cammy should recognise (labels only)'],
          ['Metrics', 'Frame rates and reaction time'],
          ['Disable Actions', 'Switch all gesture control off; same as `cammy-ctl disable`'],
        ]}
      />

      <h2>When nothing happens</h2>
      <p>
        A "Not working" card under the camera picture lists what is missing and how to fix
        it. No card and still no reaction: check that "Disable Actions" has not been pressed and
        that the hand is fully inside the picture.
      </p>
      <p>
        "Problem in config.json" there means a mistake in the settings file: Cammy ignores what it
        cannot use and names it. If a setting is saved on this page meanwhile, your version of the
        file is kept as <code>config.json.broken</code>. See{' '}
        <DocLink file="CONFIGURATION.md#when-the-file-has-a-mistake">when the file has a mistake</DocLink>.
      </p>

      <h2>More</h2>
      <p>
        The <DocLink file="MANUAL.md">user manual</DocLink> covers installation, the second camera and
        starting Cammy at login, the <DocLink file="GUIDE.md">guide</DocLink> every feature in detail,
        and the <DocLink file="CONFIGURATION.md">configuration reference</DocLink> every setting.
        They are also in the <code>docs</code> folder of your copy.
      </p>
    </div>
  )
}
