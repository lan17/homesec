//! Each media consumer already runs on a dedicated worker.

use ffmpeg_next::filter;

/// Avoid a per-CPU filter pool (and a second one for scaling) per camera graph.
pub(crate) fn single_threaded() -> filter::Graph {
    let mut graph = filter::Graph::new();
    // SAFETY: We exclusively own the graph. FFmpeg reads the thread limit
    // when adding the first filter, before graph validation.
    unsafe { (*graph.as_mut_ptr()).nb_threads = 1 };
    graph
}
