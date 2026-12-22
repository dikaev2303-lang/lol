#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
using namespace juce;

struct Knob { const char* id; const char* name; float def; };
static const Knob knobs[] = {{"input","Input",0.5f},{"gate","Gate",0.2f},{"gain","Gain",0.55f},{"bass","Bass",0.5f},
    {"mid","Middle",0.5f},{"treble","Treble",0.5f},{"presence","Presence",0.5f},{"reverb","Reverb",0.15f},{"master","Master",0.5f}};

class Amp : public AudioProcessor {
    using Filter = dsp::ProcessorDuplicator<dsp::IIR::Filter<float>, dsp::IIR::Coefficients<float>>;
    using C = dsp::IIR::ArrayCoefficients<float>;
public:
    AudioProcessorValueTreeState state { *this, nullptr, "state", layout() };
    Amp() : AudioProcessor(BusesProperties().withInput("In", AudioChannelSet::mono()).withOutput("Out", AudioChannelSet::stereo())) {}

    static AudioProcessorValueTreeState::ParameterLayout layout() {
        AudioProcessorValueTreeState::ParameterLayout l;
        for (auto& k : knobs) l.add(std::make_unique<AudioParameterFloat>(ParameterID{k.id,1}, k.name, 0.0f, 1.0f, k.def));
        l.add(std::make_unique<AudioParameterChoice>(ParameterID{"voice",1}, "Voice", StringArray{"Classic","Crown","Modern"}, 1));
        l.add(std::make_unique<AudioParameterBool>(ParameterID{"cab",1}, "Cabinet", true));
        return l;
    }
    float p(const char* id) const { return state.getRawParameterValue(id)->load(); }

    void prepareToPlay(double sr, int n) override {
        rate = sr;
        dsp::ProcessSpec mono { sr, (uint32) n, 1 }, stereo { sr, (uint32) n, 2 };
        for (auto* f : { &tight, &bass, &mid, &treble, &presence, &cabHi, &cabLo }) f->prepare(mono);
        dsp::ProcessSpec os { sr * 4, (uint32) n * 4, 1 };
        interstage.prepare(os); dc.prepare(mono);
        over.reset(); over.initProcessing((size_t) n);
        setLatencySamples(roundToInt(over.getLatencyInSamples()));
        conv.prepare(mono); verb.prepare(stereo); envelope = gateGain = 0;
    }
    void releaseResources() override {}
    bool isBusesLayoutSupported(const BusesLayout& b) const override {
        auto in = b.getMainInputChannelSet(), out = b.getMainOutputChannelSet();
        return (in == AudioChannelSet::mono() || in == AudioChannelSet::stereo())
            && (out == AudioChannelSet::mono() || out == AudioChannelSet::stereo()) && in.size() <= out.size();
    }

    void processBlock(AudioBuffer<float>& buf, MidiBuffer&) override {
        ScopedNoDenormals noDenormals;
        const int n = buf.getNumSamples();
        if (n == 0) return;
        auto* x = buf.getWritePointer(0);
        const int v = (int) p("voice");
        const float in = Decibels::decibelsToGain(p("input") * 36.0f - 18.0f);
        const float threshold = Decibels::decibelsToGain(-80.0f + p("gate") * 50.0f);
        const float release = std::exp(-1.0f / float(rate * 0.08)), smooth = std::exp(-1.0f / float(rate * 0.005));
        for (int i = 0; i < n; ++i) {
            x[i] *= in;
            envelope = jmax(std::abs(x[i]), envelope * release);
            gateGain = smooth * gateGain + (1 - smooth) * (envelope > threshold ? 1.0f : 0.0f);
            x[i] *= gateGain;
        }
        dsp::AudioBlock<float> all(buf);
        auto block = all.getSingleChannelBlock(0);
        dsp::ProcessContextReplacing<float> ctx(block);
        *tight.state = C::makeHighPass(rate, v == 0 ? 70.0f : v == 1 ? 110.0f : 160.0f);
        tight.process(ctx);

        auto up = over.processSamplesUp(block);
        *interstage.state = C::makeLowPass(rate * 4, 9000.0f);
        const float drive = Decibels::decibelsToGain(p("gain") * (v == 0 ? 30.0f : v == 1 ? 40.0f : 48.0f));
        auto* u = up.getChannelPointer(0);
        const int un = (int) up.getNumSamples();
        for (int i = 0; i < un; ++i) u[i] = std::tanh(u[i] * drive + 0.15f) - std::tanh(0.15f);
        dsp::ProcessContextReplacing<float> upCtx(up);
        interstage.process(upCtx);
        for (int i = 0; i < un; ++i) u[i] = std::tanh(u[i] * (v == 0 ? 1.5f : v == 1 ? 3.0f : 5.0f));
        over.processSamplesDown(block);

        auto g = [this](const char* id) { return Decibels::decibelsToGain((p(id) - 0.5f) * 24.0f); };
        *dc.state = C::makeHighPass(rate, 30.0f);
        *bass.state = C::makeLowShelf(rate, 150.0f, 0.707f, g("bass"));
        *mid.state = C::makePeakFilter(rate, 700.0f, 0.7f, g("mid"));
        *treble.state = C::makeHighShelf(rate, 2500.0f, 0.707f, g("treble"));
        *presence.state = C::makePeakFilter(rate, 4000.0f, 0.8f, g("presence"));
        for (auto* f : { &dc, &bass, &mid, &treble, &presence }) f->process(ctx);

        if (p("cab") > 0.5f) {
            if (hasIR) conv.process(ctx);
            else {
                *cabHi.state = C::makeHighPass(rate, 80.0f);
                *cabLo.state = C::makeLowPass(rate, 5000.0f);
                cabHi.process(ctx); cabLo.process(ctx);
            }
        }
        block.multiplyBy(p("master") * p("master") * 1.6f);
        for (int ch = 1; ch < buf.getNumChannels(); ++ch) buf.copyFrom(ch, 0, buf, 0, 0, n);
        Reverb::Parameters r;
        r.roomSize = 0.6f; r.wetLevel = p("reverb") * 0.35f; r.dryLevel = 0.5f; r.width = 1.0f;
        verb.setParameters(r);
        dsp::ProcessContextReplacing<float> out(all);
        verb.process(out);
    }

    bool loadIR(const File& f) {
        AudioFormatManager fm; fm.registerBasicFormats();
        std::unique_ptr<AudioFormatReader> reader(fm.createReaderFor(f));
        if (reader == nullptr) return false;
        conv.loadImpulseResponse(f, dsp::Convolution::Stereo::no, dsp::Convolution::Trim::yes, 0, dsp::Convolution::Normalise::yes);
        state.state.setProperty("ir", f.getFullPathName(), nullptr);
        hasIR = true;
        return true;
    }
    String irName() const {
        const String path = state.state.getProperty("ir").toString();
        return path.isEmpty() ? String("Built-in cabinet") : File(path).getFileNameWithoutExtension() + (hasIR ? "" : " (file missing)");
    }
    void getStateInformation(MemoryBlock& d) override { if (auto xml = state.copyState().createXml()) copyXmlToBinary(*xml, d); }
    void setStateInformation(const void* d, int s) override {
        if (auto xml = getXmlFromBinary(d, s)) {
            state.replaceState(ValueTree::fromXml(*xml));
            const String path = state.state.getProperty("ir").toString();
            hasIR = false;
            if (path.isNotEmpty()) loadIR(File(path));
        }
    }
    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "FOOLS CROWN - THE FOOL AMP"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 3.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const String getProgramName(int) override { return {}; }
    void changeProgramName(int, const String&) override {}
private:
    Filter tight, interstage, dc, bass, mid, treble, presence, cabHi, cabLo;
    dsp::Oversampling<float> over { 1, 2, dsp::Oversampling<float>::filterHalfBandPolyphaseIIR, true, true };
    dsp::Convolution conv;
    dsp::Reverb verb;
    std::atomic<bool> hasIR { false };
    double rate = 44100;
    float envelope = 0, gateGain = 0;
};

const Colour night(0xff0b080f), plum(0xff3a0f5c), gold(0xffc9a54a), bone(0xffe8e0ce);

struct Look : LookAndFeel_V4 {
    Look() {
        setColour(Slider::textBoxTextColourId, bone); setColour(Slider::textBoxOutlineColourId, Colours::transparentBlack);
        setColour(ComboBox::backgroundColourId, night); setColour(ComboBox::outlineColourId, gold); setColour(ComboBox::textColourId, bone);
        setColour(TextButton::buttonColourId, night); setColour(TextButton::textColourOffId, bone); setColour(ToggleButton::textColourId, bone);
    }
    void drawRotarySlider(Graphics& g, int x, int y, int w, int h, float pos, float a0, float a1, Slider&) override {
        auto r = Rectangle<int>(x, y, w, h).toFloat().withSizeKeepingCentre(58, 58);
        auto c = r.getCentre();
        g.setGradientFill(ColourGradient(Colour(0xffefd98f), r.getTopLeft(), Colour(0xff6e5420), r.getBottomRight(), false));
        g.fillEllipse(r);
        g.setColour(night); g.fillEllipse(r.reduced(8));
        const float a = a0 + pos * (a1 - a0);
        g.setColour(bone);
        g.drawLine({ c.getPointOnCircumference(8, a), c.getPointOnCircumference(21, a) }, 2.5f);
    }
};

class Editor : public AudioProcessorEditor {
public:
    Editor(Amp& a) : AudioProcessorEditor(a), amp(a) {
        setLookAndFeel(&look);
        for (int i = 0; i < 9; ++i) {
            auto& s = sliders[i];
            s.setSliderStyle(Slider::RotaryVerticalDrag);
            s.setTextBoxStyle(Slider::TextBoxBelow, true, 60, 18);
            addAndMakeVisible(s);
            attach[i] = std::make_unique<AudioProcessorValueTreeState::SliderAttachment>(a.state, knobs[i].id, s);
            s.textFromValueFunction = [](double v) { return String(v * 10, 1); };
            s.setDoubleClickReturnValue(true, knobs[i].def);
            s.updateText();
        }
        voice.addItemList({"Classic","Crown","Modern"}, 1);
        voiceA = std::make_unique<AudioProcessorValueTreeState::ComboBoxAttachment>(a.state, "voice", voice);
        cabA = std::make_unique<AudioProcessorValueTreeState::ButtonAttachment>(a.state, "cab", cab);
        load.onClick = [this] {
            chooser = std::make_unique<FileChooser>("Choose a cabinet IR", File(), "*.wav;*.aif;*.aiff");
            chooser->launchAsync(FileBrowserComponent::openMode | FileBrowserComponent::canSelectFiles, [this](const FileChooser& fc) {
                auto f = fc.getResult();
                if (f != File()) { amp.loadIR(f); repaint(); }
            });
        };
        for (auto* c : std::initializer_list<Component*>{ &voice, &cab, &load }) addAndMakeVisible(c);
        setSize(900, 500);
    }
    ~Editor() override { setLookAndFeel(nullptr); }
    void paint(Graphics& g) override {
        g.setGradientFill(ColourGradient(plum, 450, 0, night, 450, 420, false));
        g.fillAll();
        g.setColour(gold.withAlpha(0.55f));
        for (float inset : { 0.0f, 10.0f }) {
            Path arch;
            arch.startNewSubPath(130 + inset, 260);
            arch.quadraticTo(150 + inset, 80 + inset, 450, 14 + inset);
            arch.quadraticTo(750 - inset, 80 + inset, 770 - inset, 260);
            g.strokePath(arch, PathStrokeType(1.2f));
        }
        g.setColour(bone);
        g.setFont(Font(FontOptions("Old English Text MT", 58.0f, Font::plain)));
        g.drawText("Fools Crown", 0, 85, 900, 70, Justification::centred);
        g.setFont(Font(FontOptions("Georgia", 18.0f, Font::italic)));
        g.drawText("The Fool Amp", 0, 155, 900, 24, Justification::centred);
        g.drawText(amp.irName(), 300, 215, 300, 24, Justification::centred);
        g.setColour(night); g.fillRect(20, 285, 860, 190);
        g.setColour(bone); g.drawRect(20, 285, 860, 190, 2);
        g.setColour(gold); g.drawRect(26, 291, 848, 178, 1);
        g.setFont(Font(FontOptions("Georgia", 16.0f, Font::plain)));
        for (int i = 0; i < 9; ++i) g.drawText(knobs[i].name, 36 + i * 92, 310, 92, 20, Justification::centred);
    }
    void resized() override {
        for (int i = 0; i < 9; ++i) sliders[i].setBounds(36 + i * 92, 340, 92, 100);
        voice.setBounds(150, 212, 130, 30);
        load.setBounds(620, 212, 110, 30);
        cab.setBounds(400, 245, 110, 28);
    }
private:
    Amp& amp;
    Look look;
    Slider sliders[9];
    std::unique_ptr<AudioProcessorValueTreeState::SliderAttachment> attach[9];
    ComboBox voice;
    ToggleButton cab { "Cabinet" };
    TextButton load { "Load IR" };
    std::unique_ptr<AudioProcessorValueTreeState::ComboBoxAttachment> voiceA;
    std::unique_ptr<AudioProcessorValueTreeState::ButtonAttachment> cabA;
    std::unique_ptr<FileChooser> chooser;
};
AudioProcessorEditor* Amp::createEditor() { return new Editor(*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Amp(); }
