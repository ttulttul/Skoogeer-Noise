import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

function syncInputs(node, inputs = node.inputs) {
    const models = inputs.filter(input => input.type === "MODEL");
    const active = models.filter((input, i) => i < 2 || input.link != null);
    const last = Number(active.at(-1).name.split("_")[1]);
    const weights = active.map(input => input.name.replace("MODEL_", "WEIGHT_"));

    for (const widget of [...node.widgets]) {
        if (weights.includes(widget.name)) continue;
        const slot = node.findInputSlot(widget.name);
        if (slot >= 0) node.removeInput(slot);
        node.removeWidget(widget);
    }
    for (const input of [...node.inputs].reverse()) {
        if (input.type === "MODEL" && Number(input.name.split("_")[1]) > last + 1) {
            node.removeInput(node.findInputSlot(input.name));
        }
    }
    for (let i = 3; i <= last + 1; i++) {
        if (node.findInputSlot(`MODEL_${i}`) < 0) {
            node.addInput(`MODEL_${i}`, "MODEL", { shape: node.inputs[2].shape });
        }
    }
    for (const name of weights) {
        if (node.widgets.some(w => w.name === name)) continue;
        const spec = node.constructor.nodeData.input.required.WEIGHT_1;
        ComfyWidgets.FLOAT(node, name, spec, app);
        if (node.findInputSlot(name) < 0) {
            node.addInput(name, "FLOAT", { widget: { name } });
        }
    }
    node.widgets.sort((a, b) => weights.indexOf(a.name) - weights.indexOf(b.name));
    node.setSize([node.size[0], node.computeSize()[1]]);
    node.setDirtyCanvas(true, true);
}

app.registerExtension({
    name: "Skoogeer.ModelMergeMultiple",
    beforeRegisterNodeDef(nodeType, data) {
        if (data.name !== "ModelMergeMultiple") return;
        const proto = nodeType.prototype;
        const configure = proto.configure;
        proto.configure = function (info) {
            // LiteGraph restores widget values by index, so create them first.
            if (info.inputs) syncInputs(this, info.inputs);
            return configure.call(this, info);
        };
        const changed = proto.onConnectionsChange;
        proto.onConnectionsChange = function (side, index, ...args) {
            changed?.call(this, side, index, ...args);
            if (side === LiteGraph.INPUT && this.inputs[index]?.type === "MODEL") {
                queueMicrotask(() => syncInputs(this));
            }
        };
        // LiteGraph normally groups all sockets above all widgets.
        const arrange = proto._arrangeWidgets;
        proto._arrangeWidgets = function () {
            const models = this.inputs.filter(input => input.type === "MODEL");
            arrange.call(this, models.length * LiteGraph.NODE_SLOT_HEIGHT);
            let y = 4;
            for (const [index, input] of models.entries()) {
                input.pos = [LiteGraph.NODE_SLOT_HEIGHT / 2, y + LiteGraph.NODE_SLOT_HEIGHT / 2];
                // Keep the output labels clear of the interleaved weight controls.
                if (this.outputs[index]) {
                    this.outputs[index].pos = [this.size[0] - LiteGraph.NODE_SLOT_HEIGHT / 2, input.pos[1]];
                }
                y += LiteGraph.NODE_SLOT_HEIGHT;
                const widget = this.widgets.find(w => w.name === input.name.replace("MODEL_", "WEIGHT_"));
                if (widget) {
                    widget.y = y;
                    y += widget.computedHeight;
                }
            }
        };
    },
});
