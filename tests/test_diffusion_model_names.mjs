import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(new URL("../web/diffusion_model_names.js", import.meta.url), "utf8");
const name = "SkoogeerDiffusionModelNames";

function fixture() {
    let extension;
    const frames = [];
    const widgetInputs = {
        getWidgetConfig: (input) => input.config ?? ["*", {}],
        setWidgetConfig(input, config) { input.config = config; },
    };
    vm.runInNewContext(source.replace(/^import .*;/, ""), {
        app: { registerExtension(value) { extension = value; } },
        window: { comfyAPI: {widgetInputs} },
        LiteGraph: { INPUT: 1 },
        requestAnimationFrame: (fn) => frames.push(fn),
    });
    const inputs = [11, 12, 13, null].map((link, index) => ({
        name: "names.unet_name_" + (index + 1), widget: {}, link,
    }));
    const widgets = inputs.map(({name}, i) => ({name, value: ["a", "b", "c", "(skip)"][i]}));
    return {extension, frames, node: {comfyClass: name, inputs, widgets}};
}

test("reload restores missing combo metadata without rebuilding working selectors", () => {
    const {extension, node} = fixture();
    const spec = ["COMBO", {options: ["(skip)", "a", "b", "c"]}];
    const template = {input: {required: {unet_name: spec}}};
    class ListNode {
        onGraphConfigured() { this.inputs[1].config = spec; }
    }
    extension.beforeRegisterNodeDef(ListNode, {name, input: {required: {names: ["COMFY_AUTOGROW_V3", {template}]}}});
    ListNode.prototype.onGraphConfigured.call(node);
    assert.equal(node.inputs[0].config[0], "COMBO");
    assert.equal(node.inputs[0].config[1].options, spec[1].options);
    assert.equal(node.inputs[0].config[1].name, node.inputs[0].name);
    assert.equal(node.inputs[1].config, spec);
    assert.deepEqual(node.widgets.map(w => w.value), ["a", "b", "c", "(skip)"]);
});

for (const spare of ["(skip)", "a"]) {
    test("deleting the first primitive shifts values and preserves spare " + spare, () => {
        const {extension, frames, node} = fixture();
        node.widgets[3].value = spare;
        node.onConnectionsChange = () => frames.push(() => {
            node.inputs[0].link = 12;
            node.inputs[1].link = 13;
            node.inputs[2].link = null;
            node.inputs.pop();
            node.widgets.pop();
        });
        extension.nodeCreated(node);
        node.inputs[0].link = null;
        node.onConnectionsChange(1, 0, false);
        frames.forEach(fn => fn());
        assert.deepEqual(node.widgets.map(w => w.value), ["b", "c", spare]);
    });
}
