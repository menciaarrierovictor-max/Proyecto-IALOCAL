import { useEffect, useMemo, useRef, useState } from "react";
import {
  PanelLeft,
  Send,
  Bot,
  User,
  FolderOpen,
  FileText,
  Search,
  Sparkles,
  MessageSquare,
  Cpu,
  Shield,
  AlertTriangle,
  CheckCircle2,
  XCircle,
  Activity,
  Trash2,
} from "lucide-react";
import "./index.css";

type Message = {
  id: string;
  role: "user" | "assistant";
  text: string;
  meta?: {
    action?: string;
    source?: string;
    destination?: string;
    details?: Record<string, any>;
    requiresConfirmation?: boolean;
    riskLevel?: "low" | "medium" | "high" | "none";
    confirmationToken?: string | null;
    confirmationResolved?: boolean;
  };
};

type ChatSession = {
  id: string;
  title: string;
  subtitle: string;
  messages: Message[];
  createdAt: string;
};

type BackendSessionSummary = {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  last_message?: string | null;
};

type BackendSessionMessage = {
  id: string;
  session_id: string;
  role: "user" | "assistant";
  text: string;
  created_at: string;
  action?: string | null;
  risk_level?: "low" | "medium" | "high" | "none" | string | null;
  requires_confirmation?: boolean;
  confirmation_token?: string | null;
  details?: Record<string, any>;
};

const API_BASE_URL = "http://127.0.0.1:8000";

function safeString(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

function safeNumber(value: unknown, fallback?: number): number | undefined {
  return typeof value === "number" && !Number.isNaN(value) ? value : fallback;
}

function safeBoolean(value: unknown, fallback?: boolean): boolean | undefined {
  return typeof value === "boolean" ? value : fallback;
}

function safeObject(value: unknown): Record<string, any> {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, any>)
    : {};
}

async function safeJsonParse(response: Response): Promise<any> {
  const text = await response.text();

  if (!text) return {};

  try {
    return JSON.parse(text);
  } catch {
    return { raw: text };
  }
}

function getReplyText(data: any, fallback: string): string {
  return (
    safeString(data?.reply) ||
    safeString(data?.message) ||
    safeString(data?.detail) ||
    safeString(data?.raw) ||
    fallback
  );
}

function getRiskLabel(risk?: string) {
  if (risk === "high") return "Riesgo alto";
  if (risk === "medium") return "Riesgo medio";
  if (risk === "low") return "Riesgo bajo";
  return "Sin riesgo";
}

function getActionLabel(action?: string) {
  if (!action) return "unknown";

  const labels: Record<string, string> = {
    small_talk: "Conversación",
    memory_answer: "Memoria",
    list_directory: "Listar carpeta",
    list_txt_names: "Listar TXT",
    list_folder_names: "Listar carpetas",
    read_text_file: "Leer TXT",
    make_dir: "Crear carpeta",
    make_dir_with_txt: "Crear carpeta con TXT",
    move_file: "Mover archivo",
    rename_file: "Renombrar archivo",
    organize_folder: "Organizar carpeta",
    group_txt_into_folder: "Agrupar TXT",
    group_folders_into_folder: "Agrupar carpetas",
    self_review: "Autoevaluación",
    self_improve: "Auto-mejora guiada",
    guide_improvement: "Guía",
    propose_changes: "Cambios propuestos",
    apply_prepared_improvement: "Aplicar mejora",
    local_dev_help: "Ayuda técnica",
    generated_code_help: "Código generado",
    conversation_bookmark_saved: "Contexto guardado",
    conversation_bookmark_loaded: "Contexto recuperado",
    system_snapshot: "Estado del sistema",
    check_anomalies: "Chequeo de anomalías",
    check_anomalies_with_recommendation: "Anomalías y recomendación",
    unknown: "No reconocido",
    confirmed: "Acción confirmada",
    cancelled: "Acción cancelada",
    connection_error: "Error de conexión",
    confirmation_error: "Error de confirmación",
  };

  return labels[action] || action;
}

function formatPercent(value?: number | null) {
  if (typeof value !== "number") return "N/D";
  return `${value}%`;
}

function formatBoolYesNo(value?: boolean) {
  if (value === true) return "Sí";
  if (value === false) return "No";
  return "N/D";
}

function getRelativeSubtitle(createdAt: string) {
  const created = new Date(createdAt);
  const now = new Date();

  const createdDate = new Date(
    created.getFullYear(),
    created.getMonth(),
    created.getDate()
  );
  const nowDate = new Date(now.getFullYear(), now.getMonth(), now.getDate());

  const diffMs = nowDate.getTime() - createdDate.getTime();
  const diffDays = Math.floor(diffMs / (1000 * 60 * 60 * 24));

  if (diffDays === 0) return "Hoy · Conversación activa";
  if (diffDays === 1) return "Ayer · Conversación reciente";
  if (diffDays < 7) return "Esta semana · Conversación reciente";
  return "Historial · Conversación anterior";
}

function buildSubtitleFromSession(session: BackendSessionSummary) {
  const lastMessage = safeString(session.last_message, "").trim();
  if (lastMessage) {
    return lastMessage.length > 60 ? `${lastMessage.slice(0, 60)}...` : lastMessage;
  }
  return getRelativeSubtitle(session.created_at);
}

function createLocalLoadingMessage(text: string): Message {
  return {
    id: crypto.randomUUID(),
    role: "assistant",
    text,
    meta: {
      action: "small_talk",
      riskLevel: "none",
      confirmationResolved: true,
    },
  };
}

function mapBackendMessageToUiMessage(msg: BackendSessionMessage): Message {
  const details = safeObject(msg.details);
  const extra = safeObject(details?.extra);
  const preview = safeObject(details?.preview);

  return {
    id: msg.id,
    role: msg.role,
    text: safeString(msg.text, "Sin contenido"),
    meta: {
      action: safeString(msg.action ?? undefined, ""),
      source: safeString(
        details?.target_path ?? details?.source ?? details?.path ?? undefined,
        ""
      ),
      destination: safeString(
        extra?.destination_path ??
          preview?.destination_path ??
          details?.destination ??
          undefined,
        ""
      ),
      details,
      requiresConfirmation: !!msg.requires_confirmation,
      riskLevel:
        msg.risk_level === "low" ||
        msg.risk_level === "medium" ||
        msg.risk_level === "high" ||
        msg.risk_level === "none"
          ? msg.risk_level
          : "none",
      confirmationToken: msg.confirmation_token ?? null,
      confirmationResolved: !msg.requires_confirmation,
    },
  };
}

type MessageCardProps = {
  message: Message;
  onConfirm?: (token: string) => void;
  onCancel?: (token: string) => void;
  actionLoading?: boolean;
};

function MessageCard({
  message,
  onConfirm,
  onCancel,
  actionLoading = false,
}: MessageCardProps) {
  const isUser = message.role === "user";
  const details = safeObject(message.meta?.details);
  const listing = safeObject(details?.listing);
  const filePreview = safeObject(details?.file_preview);
  const fuzzyMatch = safeObject(details?.fuzzy_match);
  const selfReview = safeObject(details?.self_review);
  const guidedImprovement = safeObject(details?.guided_improvement);
  const proposedChanges = safeObject(details?.proposed_changes);
  const preview = safeObject(details?.preview);

  const requiresConfirmation = !!message.meta?.requiresConfirmation;
  const riskLevel = message.meta?.riskLevel ?? "none";
  const confirmationToken = message.meta?.confirmationToken ?? null;
  const confirmationResolved = !!message.meta?.confirmationResolved;

  const systemCpu = safeNumber(details?.cpu_percent);
  const systemRam = safeNumber(details?.ram_percent);
  const systemBattery = safeNumber(details?.battery_percent);
  const systemOnAc = safeBoolean(details?.on_ac_power);

  const anomalySnapshot = safeObject(details?.snapshot);
  const anomalyCheck = safeObject(details?.check);
  const anomalyRecommendation = safeObject(details?.recommendation);
  const recommendationSpec = safeObject(anomalyRecommendation?.spec);
  const recommendationTargets = safeObject(recommendationSpec?.targets);

  const checkSnapshot = safeObject(anomalyCheck?.snapshot);
  const effectiveSnapshot =
    Object.keys(checkSnapshot).length > 0 ? checkSnapshot : anomalySnapshot;

  const anomalyMse = safeNumber(details?.mse, safeNumber(anomalyCheck?.mse));
  const anomalyThreshold = safeNumber(
    details?.threshold,
    safeNumber(anomalyCheck?.threshold)
  );
  const isAnomaly =
    typeof details?.is_anomaly === "boolean"
      ? details.is_anomaly
      : typeof anomalyCheck?.is_anomaly === "boolean"
      ? anomalyCheck.is_anomaly
      : false;

  const hasSystemCard =
    message.meta?.action === "system_snapshot" ||
    systemCpu !== undefined ||
    systemRam !== undefined ||
    systemBattery !== undefined ||
    systemOnAc !== undefined;

  const hasAnomalyCard =
    message.meta?.action === "check_anomalies" ||
    message.meta?.action === "check_anomalies_with_recommendation" ||
    anomalyMse !== undefined ||
    anomalyThreshold !== undefined ||
    typeof details?.is_anomaly === "boolean" ||
    typeof anomalyCheck?.is_anomaly === "boolean";

  const hasRecommendationCard =
    Object.keys(anomalyRecommendation).length > 0 &&
    Object.keys(recommendationSpec).length > 0;

  const hasExtraContent =
    (message.meta?.source || message.meta?.destination) ||
    listing.folder_count !== undefined ||
    listing.file_count !== undefined ||
    !!filePreview?.content_preview ||
    (Array.isArray(fuzzyMatch?.alternatives) &&
      fuzzyMatch.alternatives.length > 0) ||
    (Array.isArray(preview?.planned_or_done_moves) &&
      preview.planned_or_done_moves.length > 0) ||
    (Array.isArray(selfReview?.strengths) && selfReview.strengths.length > 0) ||
    (Array.isArray(guidedImprovement?.steps) &&
      guidedImprovement.steps.length > 0) ||
    (Array.isArray(proposedChanges?.changes) &&
      proposedChanges.changes.length > 0) ||
    !!message.meta?.action ||
    requiresConfirmation ||
    hasSystemCard ||
    hasAnomalyCard ||
    hasRecommendationCard;

  return (
    <div className={`message-row ${isUser ? "user-row" : "assistant-row"}`}>
      <div
        className={`message-avatar ${isUser ? "user-avatar" : "assistant-avatar"}`}
      >
        {isUser ? <User size={16} /> : <Bot size={16} />}
      </div>

      <div className="message-content">
        <div className="message-role-label">{isUser ? "Tú" : "Asistente"}</div>

        <div
          className={`message-bubble ${isUser ? "user-bubble" : "assistant-bubble"}`}
        >
          {(message.text || "Sin contenido").split("\n").map((line, idx) => {
            const trimmed = line.trim();
            const isSeparator = /^=+$/.test(trimmed);
            const isTitle =
              trimmed.length > 0 &&
              trimmed === trimmed.toUpperCase() &&
              !trimmed.startsWith("•") &&
              !trimmed.match(/^\d+\./) &&
              !isSeparator;

            if (trimmed === "") {
              return <div key={idx} style={{ height: "10px" }} />;
            }

            if (isSeparator) {
              return (
                <div
                  key={idx}
                  style={{
                    height: "1px",
                    background: "rgba(148, 163, 184, 0.22)",
                    margin: "10px 0",
                    borderRadius: "999px",
                  }}
                />
              );
            }

            if (isTitle) {
              return (
                <div
                  key={idx}
                  style={{
                    fontWeight: 700,
                    letterSpacing: "0.02em",
                    marginTop: "6px",
                    marginBottom: "6px",
                  }}
                >
                  {trimmed}
                </div>
              );
            }

            return (
              <div key={idx} style={{ marginBottom: "4px" }}>
                {line}
              </div>
            );
          })}
        </div>

        {!isUser && hasExtraContent && (
          <div className="action-card compact-card">
            {message.meta?.action && (
              <div className="action-box">
                <div className="action-box-title">
                  <FolderOpen size={15} />
                  Acción detectada
                </div>
                <p>{getActionLabel(message.meta.action)}</p>
              </div>
            )}

            <div className="action-box">
              <div className="action-box-title">
                <Shield size={15} />
                Estado
              </div>
              <p>
                <strong>Riesgo:</strong> {getRiskLabel(riskLevel)}
              </p>
              <p>
                <strong>Confirmación:</strong>{" "}
                {requiresConfirmation
                  ? confirmationResolved
                    ? "Resuelta"
                    : "Pendiente"
                  : "No requerida"}
              </p>
            </div>

            {hasSystemCard && (
              <div className="action-box">
                <div className="action-box-title">
                  <Cpu size={15} />
                  Estado del sistema
                </div>
                <p className="path-line">
                  <strong>CPU:</strong> {formatPercent(systemCpu)}
                </p>
                <p className="path-line">
                  <strong>RAM:</strong> {formatPercent(systemRam)}
                </p>
                <p className="path-line">
                  <strong>Batería:</strong> {formatPercent(systemBattery)}
                </p>
                <p className="path-line">
                  <strong>Conectado a corriente:</strong> {formatBoolYesNo(systemOnAc)}
                </p>
              </div>
            )}

            {hasAnomalyCard && (
              <div className="action-box">
                <div className="action-box-title">
                  {isAnomaly ? <AlertTriangle size={15} /> : <Activity size={15} />}
                  Chequeo de anomalías
                </div>

                <p className="path-line">
                  <strong>Resultado:</strong>{" "}
                  {isAnomaly ? "Posible anomalía detectada" : "Sin anomalía detectada"}
                </p>

                <p className="path-line">
                  <strong>MSE:</strong>{" "}
                  {typeof anomalyMse === "number" ? anomalyMse.toFixed(4) : "N/D"}
                </p>

                <p className="path-line">
                  <strong>Umbral:</strong>{" "}
                  {typeof anomalyThreshold === "number"
                    ? anomalyThreshold.toFixed(4)
                    : "N/D"}
                </p>

                <p className="path-line">
                  <strong>CPU snapshot:</strong>{" "}
                  {formatPercent(safeNumber(effectiveSnapshot?.cpu))}
                </p>

                <p className="path-line">
                  <strong>RAM snapshot:</strong>{" "}
                  {formatPercent(safeNumber(effectiveSnapshot?.ram))}
                </p>

                <p className="path-line">
                  <strong>Proceso destacado:</strong>{" "}
                  {safeString(effectiveSnapshot?.top_exe, "N/D")}
                </p>
              </div>
            )}

            {hasRecommendationCard && (
              <div className="action-box">
                <div className="action-box-title">
                  <Sparkles size={15} />
                  Recomendación
                </div>

                <p className="path-line">
                  <strong>Tipo:</strong>{" "}
                  {safeString(recommendationSpec?.action_type, "N/D")}
                </p>

                <p className="path-line">
                  <strong>Resumen:</strong>{" "}
                  {safeString(recommendationSpec?.change_summary, "N/D")}
                </p>

                <p className="path-line">
                  <strong>Ejecutable:</strong>{" "}
                  {safeString(recommendationTargets?.exe, "N/D")}
                </p>

                <p className="path-line">
                  <strong>Rollback:</strong>{" "}
                  {safeString(recommendationSpec?.rollback, "N/D")}
                </p>

                {Array.isArray(recommendationSpec?.reason_signals) &&
                  recommendationSpec.reason_signals.length > 0 && (
                    <>
                      <p className="path-line">
                        <strong>Señales:</strong>
                      </p>
                      <ul>
                        {recommendationSpec.reason_signals.map(
                          (item: string, idx: number) => (
                            <li key={idx}>{item}</li>
                          )
                        )}
                      </ul>
                    </>
                  )}
              </div>
            )}

            {(message.meta?.source || message.meta?.destination) && (
              <div className="action-box">
                <div className="action-box-title">
                  <FileText size={15} />
                  Rutas relacionadas
                </div>

                {message.meta?.source && (
                  <p className="path-line">
                    <strong>Ruta:</strong> {message.meta.source}
                  </p>
                )}

                {message.meta?.destination && (
                  <p className="path-line">
                    <strong>Destino:</strong> {message.meta.destination}
                  </p>
                )}
              </div>
            )}

            {(listing.folder_count !== undefined ||
              listing.file_count !== undefined) && (
              <div className="action-box">
                <div className="action-box-title">
                  <FolderOpen size={15} />
                  Contenido encontrado
                </div>

                <p>
                  <strong>Carpetas:</strong> {listing.folder_count ?? 0}
                </p>
                <p>
                  <strong>Archivos:</strong> {listing.file_count ?? 0}
                </p>

                {Array.isArray(listing.folders) && listing.folders.length > 0 && (
                  <p className="path-line">
                    <strong>Carpetas:</strong> {listing.folders.join(", ")}
                  </p>
                )}

                {Array.isArray(listing.files) && listing.files.length > 0 && (
                  <p className="path-line">
                    <strong>Archivos:</strong> {listing.files.join(", ")}
                  </p>
                )}
              </div>
            )}

            {filePreview?.content_preview && (
              <div className="action-box">
                <div className="action-box-title">
                  <FileText size={15} />
                  Vista previa del archivo
                </div>
                <pre className="preview-block">{filePreview.content_preview}</pre>
                {filePreview?.truncated && (
                  <p className="path-line">El contenido está truncado.</p>
                )}
              </div>
            )}

            {Array.isArray(fuzzyMatch?.alternatives) &&
              fuzzyMatch.alternatives.length > 0 && (
                <div className="action-box">
                  <div className="action-box-title">
                    <Search size={15} />
                    Coincidencias parecidas
                  </div>

                  {fuzzyMatch?.requested_name && (
                    <p className="path-line">
                      <strong>Buscabas:</strong> {fuzzyMatch.requested_name}
                    </p>
                  )}

                  {fuzzyMatch?.used_name && (
                    <p className="path-line">
                      <strong>Usado:</strong> {fuzzyMatch.used_name}
                    </p>
                  )}

                  <p className="path-line">
                    <strong>Alternativas:</strong>{" "}
                    {fuzzyMatch.alternatives.join(", ")}
                  </p>
                </div>
              )}

            {Array.isArray(preview?.planned_or_done_moves) &&
              preview.planned_or_done_moves.length > 0 && (
                <div className="action-box">
                  <div className="action-box-title">
                    <FolderOpen size={15} />
                    Vista previa de cambios
                  </div>

                  <p className="path-line">
                    <strong>Movimientos previstos:</strong>{" "}
                    {preview.planned_or_done_moves.length}
                  </p>

                  {preview.planned_or_done_moves
                    .slice(0, 8)
                    .map((move: any, idx: number) => (
                      <p key={idx} className="path-line">
                        {safeString(move?.from, "archivo")} →{" "}
                        {safeString(move?.to, "destino")}
                      </p>
                    ))}

                  {preview.planned_or_done_moves.length > 8 && (
                    <p className="path-line">
                      ...y {preview.planned_or_done_moves.length - 8} más.
                    </p>
                  )}
                </div>
              )}

            {Array.isArray(selfReview?.strengths) &&
              selfReview.strengths.length > 0 && (
                <div className="action-box">
                  <div className="action-box-title">
                    <Bot size={15} />
                    Autoevaluación
                  </div>

                  <p className="path-line">
                    <strong>Capacidades destacadas:</strong>
                  </p>
                  <ul>
                    {selfReview.strengths.slice(0, 8).map((item: string, idx: number) => (
                      <li key={idx}>{item}</li>
                    ))}
                  </ul>

                  {Array.isArray(selfReview?.weak_points) &&
                    selfReview.weak_points.length > 0 && (
                      <>
                        <p className="path-line">
                          <strong>Puntos a mejorar:</strong>
                        </p>
                        <ul>
                          {selfReview.weak_points
                            .slice(0, 5)
                            .map((item: string, idx: number) => (
                              <li key={idx}>{item}</li>
                            ))}
                        </ul>
                      </>
                    )}

                  {selfReview?.next_recommended?.title && (
                    <p className="path-line">
                      <strong>Siguiente mejora:</strong>{" "}
                      {selfReview.next_recommended.title}
                    </p>
                  )}
                </div>
              )}

            {Array.isArray(guidedImprovement?.steps) &&
              guidedImprovement.steps.length > 0 && (
                <div className="action-box">
                  <div className="action-box-title">
                    <Sparkles size={15} />
                    Guía de mejora
                  </div>

                  {guidedImprovement?.selected_improvement && (
                    <p className="path-line">
                      <strong>Mejora:</strong>{" "}
                      {guidedImprovement.selected_improvement}
                    </p>
                  )}

                  <ul>
                    {guidedImprovement.steps.map((step: string, idx: number) => (
                      <li key={idx}>{step}</li>
                    ))}
                  </ul>
                </div>
              )}

            {Array.isArray(proposedChanges?.changes) &&
              proposedChanges.changes.length > 0 && (
                <div className="action-box">
                  <div className="action-box-title">
                    <Sparkles size={15} />
                    Cambios propuestos
                  </div>

                  {proposedChanges?.selected_improvement && (
                    <p className="path-line">
                      <strong>Objetivo:</strong>{" "}
                      {proposedChanges.selected_improvement}
                    </p>
                  )}

                  <ul>
                    {proposedChanges.changes.map((change: string, idx: number) => (
                      <li key={idx}>{change}</li>
                    ))}
                  </ul>
                </div>
              )}

            {requiresConfirmation && !confirmationResolved && confirmationToken && (
              <div className="action-box">
                <div className="action-box-title">
                  {riskLevel === "high" ? (
                    <AlertTriangle size={15} />
                  ) : (
                    <Shield size={15} />
                  )}
                  Confirmación requerida
                </div>

                <p className="path-line">
                  Esta acción necesita tu confirmación antes de ejecutarse.
                </p>

                <div
                  style={{
                    display: "flex",
                    gap: "8px",
                    marginTop: "10px",
                    flexWrap: "wrap",
                  }}
                >
                  <button
                    className="pill"
                    onClick={() => onConfirm?.(confirmationToken)}
                    disabled={actionLoading}
                  >
                    <CheckCircle2 size={14} />
                    Confirmar
                  </button>

                  <button
                    className="pill"
                    onClick={() => onCancel?.(confirmationToken)}
                    disabled={actionLoading}
                  >
                    <XCircle size={14} />
                    Cancelar
                  </button>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

async function readErrorMessage(response: Response): Promise<string> {
  const parsed = await safeJsonParse(response);
  return getReplyText(parsed, `Error HTTP ${response.status}`);
}

export default function App() {
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [input, setInput] = useState("");
  const [searchTerm, setSearchTerm] = useState("");
  const [chats, setChats] = useState<ChatSession[]>([]);
  const [activeChatId, setActiveChatId] = useState<string>("");
  const [sending, setSending] = useState(false);
  const [confirmingToken, setConfirmingToken] = useState<string | null>(null);
  const [initialLoading, setInitialLoading] = useState(true);

  const messagesContainerRef = useRef<HTMLDivElement | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  const activeChat =
    chats.find((chat) => chat.id === activeChatId) ??
    chats[0] ?? {
      id: "empty",
      title: "Cargando...",
      subtitle: "Preparando conversaciones",
      createdAt: new Date().toISOString(),
      messages: [createLocalLoadingMessage("Cargando conversaciones guardadas...")],
    };

  const messages = activeChat?.messages ?? [];

  const filteredChats = useMemo(() => {
    const term = searchTerm.trim().toLowerCase();

    if (!term) return chats;

    return chats.filter((chat) => {
      const haystack = `${chat.title} ${chat.subtitle}`.toLowerCase();
      return haystack.includes(term);
    });
  }, [chats, searchTerm]);

  const pendingCount = useMemo(
    () =>
      messages.filter(
        (m) =>
          m.role === "assistant" &&
          m.meta?.requiresConfirmation &&
          !m.meta?.confirmationResolved
      ).length,
    [messages]
  );

  useEffect(() => {
    const container = messagesContainerRef.current;
    const end = messagesEndRef.current;

    if (!container || !end) return;

    requestAnimationFrame(() => {
      end.scrollIntoView({
        behavior: "smooth",
        block: "end",
      });
    });
  }, [messages.length, activeChatId]);

  const upsertChat = (chat: ChatSession) => {
    setChats((prev) => {
      const exists = prev.some((item) => item.id === chat.id);
      if (!exists) return [chat, ...prev];
      return prev.map((item) => (item.id === chat.id ? chat : item));
    });
  };

  const loadSessions = async () => {
    const response = await fetch(`${API_BASE_URL}/chat/sessions`);
    if (!response.ok) {
      throw new Error(await readErrorMessage(response));
    }

    const data = await safeJsonParse(response);
    const sessions: BackendSessionSummary[] = Array.isArray(data?.sessions)
      ? data.sessions
      : [];

    const mapped: ChatSession[] = sessions.map((session) => ({
      id: session.id,
      title: safeString(session.title, "Nueva conversación"),
      subtitle: buildSubtitleFromSession(session),
      messages: [],
      createdAt: session.created_at,
    }));

    setChats(mapped);

    return mapped;
  };

  const openSession = async (sessionId: string) => {
    const response = await fetch(`${API_BASE_URL}/chat/sessions/${sessionId}`);
    if (!response.ok) {
      throw new Error(await readErrorMessage(response));
    }

    const data = await safeJsonParse(response);
    const session = safeObject(data?.session);
    const messagesRaw: BackendSessionMessage[] = Array.isArray(data?.messages)
      ? data.messages
      : [];

    const mappedMessages = messagesRaw.map(mapBackendMessageToUiMessage);

    const hydratedSession: ChatSession = {
      id: safeString(session.id, sessionId),
      title: safeString(session.title, "Nueva conversación"),
      subtitle:
        mappedMessages.length > 0
          ? (() => {
              const lastText = mappedMessages[mappedMessages.length - 1].text || "";
              return lastText.length > 60 ? `${lastText.slice(0, 60)}...` : lastText;
            })()
          : getRelativeSubtitle(safeString(session.created_at, new Date().toISOString())),
      messages: mappedMessages,
      createdAt: safeString(session.created_at, new Date().toISOString()),
    };

    upsertChat(hydratedSession);
    setActiveChatId(hydratedSession.id);
  };

  const createSession = async () => {
    const response = await fetch(`${API_BASE_URL}/chat/sessions`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ title: "Nueva conversación" }),
    });

    if (!response.ok) {
      throw new Error(await readErrorMessage(response));
    }

    const session = await safeJsonParse(response);

    const newChat: ChatSession = {
      id: safeString(session.id),
      title: safeString(session.title, "Nueva conversación"),
      subtitle: "Nueva conversación",
      messages: [],
      createdAt: safeString(session.created_at, new Date().toISOString()),
    };

    setChats((prev) => [newChat, ...prev]);
    setActiveChatId(newChat.id);

    return newChat;
  };

  useEffect(() => {
    let cancelled = false;

    const bootstrap = async () => {
      try {
        const loaded = await loadSessions();

        if (cancelled) return;

        if (loaded.length > 0) {
          await openSession(loaded[0].id);
        } else {
          await createSession();
        }
      } catch (error) {
        console.error("No se pudieron cargar las sesiones:", error);

        if (!cancelled) {
          const fallbackChat: ChatSession = {
            id: "local-fallback",
            title: "Error de carga",
            subtitle: "No se pudo conectar con el backend",
            createdAt: new Date().toISOString(),
            messages: [
              createLocalLoadingMessage(
                "No he podido cargar las conversaciones guardadas. Revisa el backend."
              ),
            ],
          };
          setChats([fallbackChat]);
          setActiveChatId(fallbackChat.id);
        }
      } finally {
        if (!cancelled) {
          setInitialLoading(false);
        }
      }
    };

    bootstrap();

    return () => {
      cancelled = true;
    };
  }, []);

  const handleNewChat = async () => {
    try {
      await createSession();
      setInput("");
    } catch (error) {
      console.error("No se pudo crear la conversación:", error);
    }
  };

  const handleSelectChat = async (chatId: string) => {
    try {
      await openSession(chatId);
    } catch (error) {
      console.error("No se pudo abrir la conversación:", error);
    }
  };

  const handleDeleteChat = async (chatId: string) => {
  if (!chatId || chatId === "local-fallback") return;

  const confirmed = window.confirm(
    "¿Seguro que quieres borrar esta conversación?"
  );

  if (!confirmed) return;

  try {
    const response = await fetch(`${API_BASE_URL}/chat/sessions/${chatId}`, {
      method: "DELETE",
    });

    if (!response.ok) {
      throw new Error(await readErrorMessage(response));
    }

    const remainingChats = chats.filter((chat) => chat.id !== chatId);
    const nextChat = remainingChats[0];

    setChats(remainingChats);

    if (activeChatId === chatId) {
      if (nextChat) {
        setActiveChatId(nextChat.id);
        await openSession(nextChat.id);
      } else {
        const created = await createSession();
        setActiveChatId(created.id);
      }
    }
  } catch (error) {
    console.error("No se pudo borrar la conversación:", error);
  }
};
  const sendMessage = async () => {
    const trimmed = input.trim();
    if (!trimmed || sending || !activeChat || activeChat.id === "local-fallback") return;

    const currentChatId = activeChat.id;

    const optimisticUserMessage: Message = {
      id: crypto.randomUUID(),
      role: "user",
      text: trimmed,
    };

    setChats((prevChats) =>
      prevChats.map((chat) =>
        chat.id === currentChatId
          ? {
              ...chat,
              messages: [...chat.messages, optimisticUserMessage],
              subtitle: trimmed.length > 60 ? `${trimmed.slice(0, 60)}...` : trimmed,
            }
          : chat
      )
    );

    setInput("");
    setSending(true);

    try {
      const response = await fetch(`${API_BASE_URL}/chat/message`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          message: trimmed,
          session_id: currentChatId,
        }),
      });

      if (!response.ok) {
        const errorText = await readErrorMessage(response);
        console.error("Error en /chat/message:", response.status, errorText);
        throw new Error(errorText);
      }

      await safeJsonParse(response);
      await loadSessions();
      await openSession(currentChatId);
    } catch (error) {
      const message =
        error instanceof Error
          ? error.message
          : "No he podido conectar con el backend en este momento.";

      const errorMessage: Message = {
        id: crypto.randomUUID(),
        role: "assistant",
        text: `No he podido conectar con el backend: ${message}`,
        meta: {
          action: "connection_error",
          riskLevel: "none",
          confirmationResolved: true,
        },
      };

      setChats((prevChats) =>
        prevChats.map((chat) =>
          chat.id === currentChatId
            ? {
                ...chat,
                messages: [...chat.messages, errorMessage],
              }
            : chat
        )
      );

      console.error("Fallo al enviar mensaje:", error);
    } finally {
      setSending(false);
    }
  };

  const resolveConfirmation = async (token: string, confirmed: boolean) => {
    if (!token || confirmingToken || !activeChat || activeChat.id === "local-fallback") {
      return;
    }

    const currentChatId = activeChat.id;
    setConfirmingToken(token);

    try {
      const response = await fetch(`${API_BASE_URL}/chat/confirm`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          confirmation_token: token,
          confirmed,
          session_id: currentChatId,
        }),
      });

      if (!response.ok) {
        const errorText = await readErrorMessage(response);
        throw new Error(errorText);
      }

      await safeJsonParse(response);
      await loadSessions();
      await openSession(currentChatId);
    } catch (error) {
      const assistantMessage: Message = {
        id: crypto.randomUUID(),
        role: "assistant",
        text:
          error instanceof Error
            ? `No he podido procesar la confirmación: ${error.message}`
            : "No he podido procesar la confirmación.",
        meta: {
          action: "confirmation_error",
          requiresConfirmation: false,
          riskLevel: "none",
          confirmationResolved: true,
        },
      };

      setChats((prevChats) =>
        prevChats.map((chat) =>
          chat.id === currentChatId
            ? {
                ...chat,
                messages: [...chat.messages, assistantMessage],
              }
            : chat
        )
      );
    } finally {
      setConfirmingToken(null);
    }
  };

  return (
    <div className="app-shell refined-shell">
      {sidebarOpen && (
        <aside className="sidebar refined-sidebar">
          <div className="sidebar-top">
            <button className="new-chat-button" onClick={handleNewChat}>
              <Sparkles size={16} />
              Nueva conversación
            </button>
          </div>

          <div className="sidebar-search">
            <div className="search-box">
              <Search size={16} />
              <input
                placeholder="Buscar conversaciones"
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
              />
            </div>
          </div>

          <div className="sidebar-section-label">Conversaciones</div>

          <div className="conversation-list">
           {filteredChats.map((item) => {
  const isActive = item.id === activeChatId;

  return (
    <div
      key={item.id}
      className={`conversation-item ${
        isActive ? "conversation-item-active" : ""
      }`}
    >
      <div className="conversation-item-row">
        <button
          className="conversation-main-button"
          onClick={() => handleSelectChat(item.id)}
        >
          <div className="conversation-item-top">
            <MessageSquare size={14} />
            <span className="conversation-title">{item.title}</span>
          </div>
          <div className="conversation-subtitle">{item.subtitle}</div>
        </button>

        <button
          className="conversation-delete-button"
          onClick={() => handleDeleteChat(item.id)}
          title="Borrar conversación"
          aria-label="Borrar conversación"
        >
          <Trash2 size={14} />
        </button>
      </div>
    </div>
  );
})}

            {filteredChats.length === 0 && (
              <div className="conversation-subtitle" style={{ padding: "8px 4px" }}>
                No hay conversaciones que coincidan.
              </div>
            )}
          </div>

          <div className="sidebar-status">
            <div className="status-panel">
              <div className="status-panel-title">
                <Cpu size={16} />
                Estado del asistente
              </div>

              <div className="status-row">
                <span>Memoria corta</span>
                <strong>Activa</strong>
              </div>

              <div className="status-row">
                <span>Seguridad</span>
                <strong>Rutas seguras</strong>
              </div>

              <div className="status-row">
                <span>Modo</span>
                <strong>Conversacional</strong>
              </div>

              <div className="status-row">
                <span>Confirmaciones</span>
                <strong>{pendingCount > 0 ? `${pendingCount} pendiente(s)` : "Al día"}</strong>
              </div>
            </div>
          </div>
        </aside>
      )}

      <main className="main-area">
        <header className="topbar refined-topbar">
          <div className="topbar-left">
            <button
              className="icon-button"
              onClick={() => setSidebarOpen((prev) => !prev)}
            >
              <PanelLeft size={18} />
            </button>

            <div className="app-brand">
              <div className="app-brand-icon">
                <Bot size={16} />
              </div>
              <div>
                <div className="topbar-title">Asistente de IA local</div>
                <div className="topbar-subtitle">
                  Chat conectado a tu orquestador local
                </div>
              </div>
            </div>
          </div>

          <div className="topbar-right">
            <span className="pill pill-accent">Modo local</span>
            <span className="pill">
              {pendingCount > 0 ? `${pendingCount} confirmación(es)` : "Sin pendientes"}
            </span>
          </div>
        </header>

        <div className="content-layout refined-layout">
          <section className="chat-section">
            <div className="chat-header-block">
              <div className="chat-header-title">
                {initialLoading ? "Cargando..." : activeChat.title}
              </div>
              <div className="chat-header-subtitle">{activeChat.subtitle}</div>
            </div>

            <div className="chat-scroll-shell">
              <div
                ref={messagesContainerRef}
                className="messages-area refined-messages"
              >
                {messages.map((message) => (
                  <MessageCard
                    key={message.id}
                    message={message}
                    onConfirm={(token) => resolveConfirmation(token, true)}
                    onCancel={(token) => resolveConfirmation(token, false)}
                    actionLoading={confirmingToken === message.meta?.confirmationToken}
                  />
                ))}
                <div ref={messagesEndRef} />
              </div>

              <div className="composer-wrapper refined-composer-wrapper">
                <div className="composer-tags">
                  <span className="pill">Chat persistente</span>
                  <span className="pill">Resultados útiles</span>
                  <span className="pill">Confirmaciones</span>
                  <span className="pill">Orquestador local</span>
                </div>

                <div className="composer refined-composer">
                  <textarea
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.shiftKey) {
                        e.preventDefault();
                        sendMessage();
                      }
                    }}
                    rows={1}
                    placeholder="Escribe una orden o habla con tu asistente local..."
                    disabled={sending || activeChat.id === "local-fallback"}
                  />
                  <button
                    className="send-button refined-send-button"
                    onClick={sendMessage}
                    disabled={sending || activeChat.id === "local-fallback"}
                  >
                    <Send size={18} />
                  </button>
                </div>

                <div className="composer-footer">
                  <span>Enter para enviar · Shift+Enter para salto de línea</span>
                </div>
              </div>
            </div>
          </section>

          <aside className="right-panel">
            <div className="context-card refined-context-card">
              <div className="context-title">Panel contextual</div>

              <div className="context-box">
                <span>Proyecto</span>
                <p>IA asistente local para automatización segura</p>
              </div>

              <div className="context-box">
                <span>Chat activo</span>
                <p>{activeChat.title}</p>
              </div>

              <div className="context-box">
                <span>Estado actual</span>
                <p>
                  Interfaz conectada con persistencia real, historial recuperable,
                  confirmaciones y conversaciones guardadas en backend.
                </p>
              </div>

              <div className="context-box">
                <span>Siguientes mejoras</span>
                <ul>
                  <li>Guardar también memoria interna del agente</li>
                  <li>Mejorar conversación natural</li>
                  <li>Dashboard pequeño del sistema</li>
                  <li>Lectura y ayuda con código</li>
                </ul>
              </div>
            </div>
          </aside>
        </div>
      </main>
    </div>
  );
}