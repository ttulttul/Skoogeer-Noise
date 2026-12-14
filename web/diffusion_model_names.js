import { app } from "../../scripts/app.js";

const NODE = "SkoogeerDiffusionModelNames";

/** Return just the dynamic model slots, in socket order. */
function modelInputs(node) {
    return node.inputs.filter((input) => input.name.startsWith("names.unet_name_"));
}

/** Restored slots can have a widget locator but no config in the static node definition. */
function restoreComboConfigs(node, spec) {
    const api = window.comfyAPI?.widgetInputs;
    if (!api?.getWidgetConfig || !api.setWidgetConfig) return;
    for (const input of modelInputs(node)) {
        if (!input.widget || api.getWidgetConfig(input)?.[0] !== "*") continue;
        api.setWidgetConfig(input, [spec[0], {
            ...spec[1],
            name: input.name,
            display_name: input.name.split(".").pop(),
        }]);
    }
}

/** Autogrow compacts links on the next frame, leaving the old combo values in place. */
function followCompaction(node) {
    const inputs = modelInputs(node);
    const widgets = new Map(node.widgets.map((widget) => [widget.name, widget]));
    const values = new Map(inputs.map((input) => [input.link, widgets.get(input.name)?.value]));
    const spare = inputs.at(-1);
    const spareValue = spare.link == null ? widgets.get(spare.name)?.value : "(skip)";
    requestAnimationFrame(() => {
        const remaining = modelInputs(node);
        if (remaining.length >= inputs.length) return;
        for (const input of remaining) {
            const widget = widgets.get(input.name);
            const value = input.link == null ? spareValue : values.get(input.link);
            if (widget && value !== undefined) widget.value = value;
        }
    });
}

app.registerExtension({
    name: "Skoogeer.DiffusionModelNames",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE) return;
        const template = nodeData.input?.required?.names?.[1]?.template;
        const spec = template?.input?.required?.unet_name;
        if (spec?.[0] !== "COMBO") return;
        const original = nodeType.prototype.onGraphConfigured;
        nodeType.prototype.onGraphConfigured = function (...args) {
            const result = original?.apply(this, args);
            restoreComboConfigs(this, spec);
            return result;
        };
    },
    nodeCreated(node) {
        if (node.comfyClass !== NODE) return;
        const original = node.onConnectionsChange;
        node.onConnectionsChange = function (type, slot, connected, ...args) {
            const result = original?.call(this, type, slot, connected, ...args);
            if (!app.configuringGraph && type === LiteGraph.INPUT && !connected &&
                this.inputs[slot]?.name.startsWith("names.unet_name_")) {
                followCompaction(this);
            }
            return result;
        };
    },
});
